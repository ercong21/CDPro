"""evaluation on sequence labeling tasks (pos tagging, NER) with Large Language Models"""

import argparse
import glob
import logging
import os
import random
from collections import OrderedDict

import numpy as np
import torch
from sklearn.metrics import precision_score, recall_score, f1_score
from tqdm import tqdm

from transformers import (
    MT5Config, 
    MT5Tokenizer, 
    MT5ForConditionalGeneration,
    BloomConfig, 
    BloomTokenizerFast, 
    BloomForCausalLM,
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
)

from processors.udpos import UdposProcessor
from processors.utils import InputExample
from preprocessor import LLMPreprocessor


logger = logging.getLogger(__name__)

MODEL_CLASSES = {
    "bloom": (BloomConfig, BloomForCausalLM, BloomTokenizerFast),
    'mt0': (MT5Config, MT5ForConditionalGeneration, MT5Tokenizer),
    'llama': (AutoConfig, AutoModelForCausalLM, AutoTokenizer)
}

PROCESSORS = {
    'udpos-llm':UdposProcessor,
}

def compute_metrics(preds, labels):
    scores = {
        "f1": f1_score(preds,labels,average='weighted'),
        "num": len(preds),
        "correct": (preds == labels).sum(),
        "precision": precision_score(preds,labels,average='weighted'),
        "recall": recall_score(preds,labels,average='weighted'),
        'acc': (preds == labels).sum()/len(preds)
    }
    return scores


def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)

def evaluate(args, model, preprocessor, tokenizer, language='en', 
            output_file=None, label_list=None):
    """Evaluate the model."""
    eval_task = args.task_name
    eval_output_dir = args.output_dir

    results = {}

    processor = PROCESSORS[eval_task]()

    logger.info("Creating features from dataset file at %s", args.data_dir)
    label_list = processor.get_labels()
    # examples = processor.get_examples(args.data_dir, language, split='test')
    examples = processor.get_examples(args.data_dir, language, split='test')

    if not os.path.exists(eval_output_dir):
        os.makedirs(eval_output_dir)
        
    # Eval!
    logger.info("***** Running evaluation {} {} *****".format(args.model_id, language))
    logger.info("  Num examples = %d", len(examples))
        
    predictions, preds, out_label_ids, all_indices = evaluate_single_step(
        model, examples, preprocessor, tokenizer, args, prompt_type='regular', label_list=label_list
    )

    results['indices'] = all_indices
    results['predictions'] = predictions
    results['logits'] = preds
    results['labels'] = out_label_ids

    results.update(compute_metrics(results['predictions'], results['labels']))
    
    if output_file:
        logger.info("***** Save prediction ******")
        with open(output_file, 'w', encoding='utf-8') as f_out:
            f_out.write('Prediction\tLabel\tLogits\n')
            for p, l, logits in zip(list(results['predictions']), list(out_label_ids), preds):
                f_out.write('{}\t{}\t{}\n'.format(p, l, logits))
            
    return results

def evaluate_single_step(model, examples, preprocessor, tokenizer, args, prompt_type, label_list):
    preds = []
    predictions = []
    labels = []
    indices = []
    for idx in tqdm(range(len(examples)), desc="Evaluating"):
        example = examples[idx]
        for pos in range(len(example.text_a)):
            example.idx = pos
            input_ids = preprocessor.pvp.encode_direct(example, prompt_type=prompt_type)
            input_ids = {key: value.to(args.device) for key, value in input_ids.items()}

        
            labels.append(label_list.index(example.text_b[pos]))
            indices.append(f"{idx}-{pos}")

            with torch.no_grad():
                logits = llm_eval_step(input_ids, preprocessor, model, label_list, prompt_type)

            logits = logits.detach().cpu().tolist()
            preds.extend(logits)
            prediction = np.argmax(logits, axis=1)[0]
            label_word = label_list[prediction]
            
            # enable double prediction
            if label_word in preprocessor.pvp.double_labels:
                if 'Mistral' in args.model_id:
                    label_list_double = OrderedDict({'J': 'ADJ', 'P': 'ADP', 'V': 'ADV'})
                elif 'meta-llama' in args.model_id:
                    label_list_double = OrderedDict({'J': 'ADJ', 'P': 'ADP', 'V': 'ADV'}) \
                        if label_word.startswith('A') else OrderedDict({'ART': 'PART', 'UN': 'PUNCT'})
                elif 'bloom' in args.model_id:
                    label_list_double = OrderedDict({'J': 'ADJ', 'V': 'ADV'}) \
                        if label_word in ['ADJ', 'ADV'] else OrderedDict({'DP': 'ADP', 'UX': 'AUX'})
                
                new_label = example.label + [preprocessor.pvp.double_labels[label_word]]
                new_example = InputExample(guid=idx, text_a=example.text_a, text_b=example.text_b, idx=pos, label=new_label)
                new_input_ids = preprocessor.pvp.encode_direct(new_example, prompt_type='double')
                new_input_ids = {key: value.to(args.device) for key, value in input_ids.items()}
                with torch.no_grad():
                    new_logits = llm_eval_step(new_input_ids, preprocessor, model, label_list_double, 'double')
                new_logits = new_logits.detach().cpu().tolist()
                new_prediction = prediction = np.argmax(new_logits, axis=1)[0]
                prediction = label_list.index(list(label_list_double.values())[new_prediction])
                    
            
            predictions.append(prediction)
            example.label.append(label_list[prediction])                            
        
    return np.array(predictions), preds, np.array(labels), indices 

def double_predict(predictions, args, model, preprocessor, tokenizer, label_list, examples):
    if args.model_id == 'meta-llama/Llama-2-13b-chat-hf':
        new_ids_a = []
        new_ids_p = []
        new_examples_a = []
        new_examples_p = []
        for idx, (pred, example) in enumerate(zip(predictions, examples)):
            if label_list[pred] in preprocessor.pvp.double_labels:
                text_a = example.text_a
                text_b = example.text_b
                label = preprocessor.pvp.double_labels[label_list[pred]]
                new_example = InputExample(guid=idx, text_a=text_a, text_b=text_b, label=label)
                if label_list[pred].startswith('A'):
                    new_examples_a.append(new_example)
                    new_ids_a.append(idx)
                elif label_list[pred].startswith('P'):
                    new_examples_p.append(new_example)
                    new_ids_p.append(idx)
                    
        label_list_a = OrderedDict({'J': 'ADJ', 'P': 'ADP', 'V': 'ADV'})
        label_list_p = OrderedDict({'ART': 'PART', 'UN': 'PUNCT'})
        
        if new_examples_a:
            predictions_a, _, _, _ = evaluate_single_step(model, new_examples_a, preprocessor, tokenizer, args, prompt_type='double', 
                                                    label_list=list(label_list_a.keys()))
            predictions_a = [label_list.index(list(label_list_a.values())[pred]) for pred in predictions_a]
        else:
            predictions_a = []
        if new_examples_p:
            predictions_p, _, _, _ = evaluate_single_step(model, new_examples_p, preprocessor, tokenizer, args, prompt_type='double', 
                                                    label_list=list(label_list_p.keys()))      
            predictions_p = [label_list.index(list(label_list_p.values())[pred]) for pred in predictions_p]
        else:
            predictions_p = []
        
        if new_ids_a + new_ids_p:
            for idx, pred in zip(new_ids_a + new_ids_p, predictions_a+predictions_p):
                predictions[idx] = pred
            
    elif 'bloom' in args.model_id:
        new_ids_a = []
        new_ids_ad = []
        new_examples_a = []
        new_examples_ad = []
        for idx, (pred, example) in enumerate(zip(predictions, examples)):
            if label_list[pred] in preprocessor.pvp.double_labels:
                text_a = example.text_a
                text_b = example.text_b
                label = preprocessor.pvp.double_labels[label_list[pred]]
                new_example = InputExample(guid=idx, text_a=text_a, text_b=text_b, label=label)
                if label_list[pred] in ['ADJ', 'ADV']:
                    new_examples_ad.append(new_example)
                    new_ids_ad.append(idx)
                elif label_list[pred] in ['ADP', 'AUX']:
                    new_examples_a.append(new_example)
                    new_ids_a.append(idx)
                    
        label_list_ad = OrderedDict({'J': 'ADJ', 'V': 'ADV'})
        label_list_a = OrderedDict({'DP': 'ADP', 'UX': 'AUX'})
        
        if new_examples_ad:
            predictions_ad, _, _, _ = evaluate_single_step(model, new_examples_ad, preprocessor, tokenizer, args, prompt_type='double', 
                                                    label_list=list(label_list_ad.keys()))
            predictions_ad = [label_list.index(list(label_list_ad.values())[pred]) for pred in predictions_ad]
        else:
            predictions_ad = []
        if new_examples_a:
            predictions_a, _, _, _ = evaluate_single_step(model, new_examples_a, preprocessor, tokenizer, args, prompt_type='double', 
                                                    label_list=list(label_list_a.keys()))
            predictions_a = [label_list.index(list(label_list_a.values())[pred]) for pred in predictions_a]
        else:
            predictions_a = []
        
        if new_examples_a + new_examples_ad:
            for idx, pred in zip(new_ids_a + new_ids_ad, predictions_a+predictions_ad):
                predictions[idx] = pred
            
    else:
        new_ids = []
        new_examples = []
        for idx, (pred, example) in enumerate(zip(predictions, examples)):
            if label_list[pred] in preprocessor.pvp.double_labels:
                text_a = example.text_a
                text_b = example.text_b
                label = preprocessor.pvp.double_labels[label_list[pred]]
                new_example = InputExample(guid=idx, text_a=text_a, text_b=text_b, label=label)
                new_examples.append(new_example)
                new_ids.append(idx)
                
        if 'mt' in args.model_id:
            label_list_double = OrderedDict({'ADP': 'ADP', 'AUX': 'AUX', 'NUM': 'NUM', 'SYM': 'SYM'})
        elif 'Mistral' in args.model_id:
            label_list_double = OrderedDict({'J': 'ADJ', 'P': 'ADP', 'V': 'ADV'})
        
        if new_examples:
            double_predictions, _, _, _ = evaluate_single_step(model, new_examples, preprocessor, tokenizer, args, prompt_type='double', 
                                                    label_list=list(label_list_double.keys()))
            
            double_predictions = [label_list.index(list(label_list_double.values())[pred]) for pred in double_predictions]
            
            for idx, pred in zip(new_ids, double_predictions):
                predictions[idx] = pred
    
    return predictions

def llm_eval_step(batch, preprocessor, model, label_list, prompt_type):
    """Perform an LLM evaluation step."""
    outputs = model(**batch)
    next_token_logits = outputs.logits[:, -1, :]
    
    return preprocessor.pvp.get_verbalizer_logits(next_token_logits, label_list, prompt_type)

# def generate_default_inputs(batch, tokenizer, model_type):
#     inputs = {'input_ids': batch['input_ids'], 'attention_mask': batch['attention_mask']}
#     if model_type in ['mt0']:
#         tokenizer.add_special_tokens({"bos_token": "<s>"})
#         inputs['decoder_input_ids'] = torch.tensor([[tokenizer.bos_token_id]]*batch['input_ids'].shape[0]).to(batch['input_ids'].device)
#     return inputs

def evaluate_direct(args, model, preprocessor, tokenizer, language='en', 
                    output_file=None, label_list=None):
    """Evalute the model."""
    eval_task = args.task_name
    eval_output_dir = args.output_dir

    results = {}

    processor = PROCESSORS[eval_task]()

    logger.info("Creating features from dataset file at %s", args.data_dir)
    label_list = processor.get_labels()
    # examples = processor.get_examples(args.data_dir, language, split='test')[:200]
    examples = processor.get_examples(args.data_dir, language, split='test')


    if not os.path.exists(eval_output_dir):
        os.makedirs(eval_output_dir)
                
    # Eval!
    logger.info("***** Running evaluation {} {} *****".format(args.model_id, language))
    logger.info("  Num examples = %d", len(examples))
            

    outputs, generations, out_label_ids, all_indices = direct_eval_step(model, examples, preprocessor, tokenizer, args, prompt_type='regular', label_list=label_list)
    
    results['indices'] = all_indices
    results['predictions'] = outputs
    results['labels'] = out_label_ids
    results['generations'] = generations

    results.update(compute_metrics(results['predictions'], results['labels']))

    if output_file:
        logger.info("***** Save prediction ******")
        with open(output_file, 'w', encoding='utf-8') as f_out:
            f_out.write('Prediction\tLabel\tContents\n')
            for p, l, generation in zip(list(results['predictions']), list(out_label_ids), generations):
                f_out.write('{}\t{}\t{}\n'.format(p, l, generation))
            
    return results


def direct_eval_step(model, examples, preprocessor, tokenizer, args, prompt_type='regular', label_list=None):
    
    preds = []
    generations = []
    for idx in tqdm(range(0, len(examples), args.eval_batch_size), desc="Evaluating"):
        batch_examples = examples[idx: idx+args.eval_batch_size]
        input_ids = preprocessor.pvp.encode_direct(batch_examples, prompt_type=prompt_type)
        input_ids = {key: value.to(args.device) for key, value in input_ids.items()}
        

        model.eval()
        labels = [label_list.index(example.label) for example in batch_examples]
        indices = [idx+i for i in range(args.eval_batch_size)]

        with torch.no_grad():
            outputs = model.generate(**input_ids, max_new_tokens=15 if args.model_type=='mt0' else 5)
            max_seq_length = input_ids['input_ids'].shape[1]
            verbalizers = [preprocessor.pvp.verbalize(label) for label in label_list]
            for output in outputs:
                if args.model_type == 'mt0':
                    generation = tokenizer.decode(output[1:-1])
                else:
                    generation = tokenizer.decode(output[max_seq_length:-1])
                generations.append(generation.strip())
            
                pred_label_id = None
                for label_id, label_word in enumerate(verbalizers):
                    if label_word[0].lower() in generation.strip().lower():
                        pred_label_id = label_id
                if pred_label_id is None:
                    pred_label_id = len(label_list)
                preds.append(pred_label_id)
                
        if idx == 0:
            out_label_ids = np.array(labels)
            all_indices = np.array(indices)
        else:
            out_label_ids = np.append(out_label_ids, np.array(labels), axis=0)
            all_indices = np.append(all_indices, np.array(indices), axis=0)                

    return preds, generations, out_label_ids, all_indices


def main():
    parser = argparse.ArgumentParser()

    # Required parameters
    parser.add_argument(
        "--data_dir",
        default=None,
        type=str,
        required=True,
        help="The input data dir. Should contain the .tsv files (or other data files) for the task.",
    )
    parser.add_argument(
        "--model_type",
        default=None,
        type=str,
        required=True,
        help="Model type selected in the list: " + ", ".join(MODEL_CLASSES.keys()),
    )
    parser.add_argument(
        "--model_id",
        default=None,
        type=str,
        required=True,
        help="Path to pre-trained model or shortcut name",
    )
    parser.add_argument(
        "--predict_languages", type=str, default="en", help="prediction languages separated by ','."
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        type=str,
        required=True,
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--task_name",
        default="xnli",
        type=str,
        required=True,
        help="The task name",
    )

    # Other parameters
    parser.add_argument(
        "--config_name", default="", type=str, help="Pretrained config name or path if not the same as model_name"
    )
    parser.add_argument(
        "--tokenizer_name",
        default="",
        type=str,
        help="Pretrained tokenizer name or path if not the same as model_name",
    )
    parser.add_argument(
        "--cache_dir",
        default="",
        type=str,
        help="Where do you want to store the pre-trained models downloaded from s3",
    )
    parser.add_argument(
        "--max_seq_length",
        default=128,
        type=int,
        help="The maximum total input sequence length after tokenization. Sequences longer "
            "than this will be truncated, sequences shorter will be padded.",
    )
    parser.add_argument("--do_predict_direct", action="store_true",
                        help="Whether to run direct prediction (evaluated on the generate contents of LLMs directly)")

    parser.add_argument("--test_split", type=str, default="test", help="split of test set")

    parser.add_argument(
        "--per_gpu_eval_batch_size", default=8, type=int, help="Batch size per GPU/CPU for evaluation."
    )
    parser.add_argument("--log_file", default="train", type=str, help="log file")
    parser.add_argument("--no_cuda", action="store_true", help="Avoid using CUDA when available")
    parser.add_argument(
        "--overwrite_output_dir", action="store_true", help="Overwrite the content of the output directory"
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed for initialization")
    parser.add_argument('--pattern_id', type=int, default='0', help='Prompt template')
    parser.add_argument('--have_instruction', action='store_true', help='whether to add task description to the prompt')
    parser.add_argument('--zero_shot', action='store_true', help='whether to perform a zero-shot learning')
    parser.add_argument('--fp', type=int, help='floating point', default=16, choices=[32, 16, 8, 4])
    parser.add_argument("--hf_token", type=str, default=None, help="used to have access to some LLMs on HF.")

    args = parser.parse_args()

    if (
            os.path.exists(args.output_dir)
            and os.listdir(args.output_dir)
            and not args.overwrite_output_dir
    ):
        raise ValueError(
            "Output directory ({}) already exists and is not empty. Use --overwrite_output_dir to overcome.".format(
                args.output_dir
            )
        )
    elif not os.path.exists(args.output_dir):
        os.mkdir(args.output_dir)

    logging.basicConfig(
        handlers=[logging.FileHandler(os.path.join(args.output_dir, args.log_file)), logging.StreamHandler()],
        format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.INFO)
    logging.info("Input args: %r" % args)


    # Setup CUDA, GPU & distributed training
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.device = device
    args.n_gpu = torch.cuda.device_count()
    
    args.eval_batch_size = args.n_gpu * args.per_gpu_eval_batch_size

    # Setup logging
    logger.warning(
        "device: %s, n_gpu: %s",
        device,
        args.n_gpu,
    )

    # Set seed
    set_seed(args)

    # Prepare dataset
    if args.task_name not in PROCESSORS:
        raise ValueError("Task not found: %s" % (args.task_name))
    processor = PROCESSORS[args.task_name]()
    label_list = processor.get_labels()
    num_labels = len(label_list)

    # load the model and tokenizer
    args.model_type = args.model_type.lower()
    config_class, model_class, tokenizer_class = MODEL_CLASSES[args.model_type]
    config = config_class.from_pretrained(
        args.config_name if args.config_name else args.model_id,
        num_labels=num_labels,
        finetuning_task=args.task_name,
        cache_dir=args.cache_dir if args.cache_dir else None,
        token=args.hf_token,
    )
    logger.info("config = {}".format(config))

    tokenizer = tokenizer_class.from_pretrained(
        args.tokenizer_name if args.tokenizer_name else args.model_id,
        cache_dir=args.cache_dir if args.cache_dir else None,
        padding_side = 'left'
    )        
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    if args.fp == 32:
        model = model_class.from_pretrained(args.model_id, token=args.hf_token, device_map=args.device)
    elif args.fp == 16:
        model = model_class.from_pretrained(args.model_id, token=args.hf_token)
        model = model.half()
        model.to(args.device)
    elif args.fp == 8:
        model = model_class.from_pretrained(args.model_id, token=args.hf_token, device_map=args.device, load_in_8bit=True)
    elif args.fp == 4:
        model = model_class.from_pretrained(args.model_id, token=args.hf_token, device_map=args.device, load_in_4bit=True)
    else:
        raise ValueError("invalid fp precision")
    
    logger.info("Evaluation parameters %s", args)

    preprocessor = LLMPreprocessor(tokenizer, label_list, args.max_seq_length, args.task_name, args.pattern_id, model_id=args.model_id, \
                                have_instruction=args.have_instruction, zero_shot=args.zero_shot)    

    output_predict_file = os.path.join(args.output_dir, args.test_split + '_results.txt')
    total = total_correct = 0.0
    with open(output_predict_file, 'a') as writer:
        writer.write('======= Predict using the model {}:\n'.format(args.model_id))
        for language in args.predict_languages.split(','):
            output_file = os.path.join(args.output_dir, 'test-{}.tsv'.format(language))
            if args.do_predict_direct:
                result = evaluate_direct(args, model, preprocessor, tokenizer, language=language, output_file=output_file)
            else:
                result = evaluate(args, model, preprocessor, tokenizer, language=language, output_file=output_file)
            writer.write('{}={}\n'.format(language, result['f1']))
            writer.write('{}={}\n'.format(language, result['acc']))
            logger.info('{}={}'.format(language, result['f1']))
            logger.info('{}={}'.format(language, result['acc']))
            total += result['num']
            total_correct += result['correct']
        writer.write('total={}\n'.format(total_correct / total))

if __name__ == "__main__":
    main()
