"""
This file contains the pattern (prompt template) verbalizer pairs for different tasks.
"""
import random
import string
from abc import ABC, abstractmethod
from collections import defaultdict

from typing import Tuple, Union, List
import torch

from processors.utils import InputExample, get_verbalization_ids
import logging

logger = logging.getLogger(__name__)

# used for designing the prompt template for data example
FilledPattern = Tuple[List[Union[str, Tuple[str, bool]]], List[Union[str, Tuple[str, bool]]]]
    
class LLMPVP(ABC):
    """
    This class contains functions to apply patterns and verbalizers as required by prompt learning.
    Each task requires its own custom implementation (processor) of llm pvp.
    """

    def __init__(self, tokenizer, label_list,  max_seq_length, pattern_id: int = 0, verbalizer_file: str = None, model_id: str = None, have_instruction: bool = False,
                 do_predict_direct: bool = False, replace: bool = False):
        """
        Create a new LLMPVP.

        :param tokenizer: the tokenizer for the underlying language model
        :param label_list: the label list for the task
        :param max_seq_length: maximum sequence length of the model
        :param pattern_id: the pattern id to use
        :param verbalizer_file: an optional file that contains the verbalizer to be used
        :param seed: a seed to be used for generating random numbers if necessary
        """
        self.tokenizer = tokenizer
        self.label_list = label_list
        self.max_seq_length=max_seq_length
        self.pattern_id = pattern_id
        self.model_id = model_id 
        self.have_instruction = have_instruction
        self.do_predict_direct = do_predict_direct
        self.replace = replace

        if verbalizer_file:
            self.verbalize = PVP._load_verbalizer_from_file(verbalizer_file, self.pattern_id)

    @property
    def max_num_verbalizers(self) -> int:
        """Return the maximum number of the verbalizers across all labels."""
        return max(len(self.verbalize(label)) for label in self.config.label_list)

    def encode(self, example: InputExample, priming: bool = False, labeled: bool = False,
                max_length = None) -> List[int]:
        """
        Encode an input example using this pattern verbalizer pair

        :param example: an input example to encode
        :param priming: whether to use this example for priming
        :param labeled: if "priming=True", whether the label should be appended to this example
        :return: a list of input ids
        """

        if not priming:
            assert not labeled, "'labeled' can only be set to true if 'priming' is also set to true."

        tokenizer = self.tokenizer  # type: PreTrainedTokenizer
        prompt = self.get_prompt(example)

        
        # if example.guid.split('-')[-1] == '10':
        #     logger.info("Prompt examples: ")
        #     logger.info(prompt)
        
        if max_length:
            return tokenizer(prompt, truncation=True, max_length=max_length).input_ids
        else:
            return tokenizer(prompt, truncation=True, max_length=self.max_seq_length).input_ids


    def encode_direct(self, examples: List[InputExample], priming: bool = False, labeled: bool = False,
                max_length = None, prompt_type='regular', zero_shot=False) -> List[int]:
        """
        Encode an input example using this pattern verbalizer pair

        :param example: an input example to encode
        :param priming: whether to use this example for priming
        :param labeled: if "priming=True", whether the label should be appended to this example
        :return: a list of input ids
        """

        if not priming:
            assert not labeled, "'labeled' can only be set to true if 'priming' is also set to true."

        tokenizer = self.tokenizer  # type: PreTrainedTokenizer
        prompts = [self.get_prompt(example, prompt_type, zero_shot=zero_shot) for example in examples]
        # print(prompts[0])
        
        # if example.guid.split('-')[-1] == '10':
        #     logger.info("Prompt examples: ")
        #     logger.info(prompt)
        if max_length:
            inputs = tokenizer(prompts, return_tensors="pt", padding='max_length', max_length=max_length, truncation=True)
        else:
            inputs = tokenizer(prompts, return_tensors="pt", padding='max_length', max_length=self.max_seq_length, truncation=True)
        

        batch = {'input_ids': inputs['input_ids'], 'attention_mask': inputs['attention_mask']}
        if 'mt' in self.model_id and not self.do_predict_direct:
            tokenizer.add_special_tokens({"bos_token": "<s>"})
            if prompt_type == 'regular':
                batch['decoder_input_ids'] = torch.tensor([[tokenizer.bos_token_id]]*inputs['input_ids'].shape[0])
            elif prompt_type == 'double':
                batch['decoder_input_ids'] = torch.tensor([[tokenizer.bos_token_id, 259]]*inputs['input_ids'].shape[0])
        
        return batch


    @staticmethod
    def _remove_last(parts: List[Tuple[str, bool]]):
        last_idx = max(idx for idx, (seq, shortenable) in enumerate(parts) if shortenable and seq)
        parts[last_idx] = (parts[last_idx][0][:-1], parts[last_idx][1])

    def get_verbalizer_logits(self, logits: torch.Tensor, label_list=None, prompt_type=None) -> torch.Tensor:
        if not label_list:
            label_list = self.label_list
            
        verbalizer_logits = []

        for label in label_list:
            verbalizers = self.verbalize(label)
            for verbalizer in verbalizers:
                if 'bloom' in self.model_id and prompt_type == 'regular':
                    verbalizer = ' ' + verbalizer
                verbalizer_id = get_verbalization_ids(verbalizer, self.tokenizer, force_single_token=True, prompt_type=prompt_type)
                assert verbalizer_id != self.tokenizer.unk_token_id, "verbalization was tokenized as <UNK>"
                verbalizer_logits.append(logits[:, verbalizer_id])     
        return torch.stack(verbalizer_logits, dim=1)

    @abstractmethod
    def get_prompt(self, example: InputExample) -> str:
        """
        Given an input example, apply a pattern to obtain the prompt as input taken by the LLM in string format.

        :param example: the input example to be processed
        :return: a string of prompt as input
        """
        pass

    @abstractmethod
    def verbalize(self, label) -> List[str]:
        """
        Return all verbalizations for a given label

        :param label: the label
        :return: the list of all verbalizations to the label
        """
        pass
    

class UdposLLMPVP(LLMPVP):

    # Verbalizer for llama models
    VERBALIZER = {
    "ADJ": ['ADJ'],
    "ADP": ['ADP'],
    "ADV": ['ADV'],
    "AUX": ['AUX'],
    "CCONJ": ['CCONJ'],
    "DET": ['DET'],
    "INTJ": ['INTJ'],
    "NOUN": ['NOUN'],
    "NUM": ['NUM'],
    "PART": ['PART'],
    "PRON": ['PRON'],
    "PROPN": ["PROPN"],
    "PUNCT": ['PUNCT'],
    "SCONJ": ['SCONJ'],
    "SYM": ["SYM"],
    "VERB": ["VERB"],
    "X": ["X"],
    'J': ['J'] ,
    'P': ['P'] ,
    'V': ['V'] ,
    'ART': ['ART'] ,
    'UN': ['UN'] ,
    'DP': ['DP'] ,
    'UX': ['UX'] ,
    }
    
    # Verbalizer for llama models(label words)
    VERBALIZER_B = {
    "ADJ": ['adjective'],
    "ADP": ['position'],
    "ADV": ['verbal'],
    "AUX": ['auxiliary'],
    "CCONJ": ['coordinating'],
    "DET": ['determiner'],
    "INTJ": ['interjection'],
    "NOUN": ['noun'],
    "NUM": ['numeral'],
    "PART": ['particle'],
    "PRON": ['pronoun'],
    "PROPN": ["property"],
    "PUNCT": ['punctuation'],
    "SCONJ": ['subcoordinating'],
    "SYM": ["symbol"],
    "VERB": ["verb"],
    "X": ["other"],
    'J': ['J'] ,
    'P': ['P'] ,
    'V': ['V'] ,
    'ART': ['ART'] ,
    'UN': ['UN'] ,
    'DP': ['DP'] ,
    'UX': ['UX'] ,
    }
    
    # for llama-2
    DOUBLE_LABELS_A = {
    'ADJ': ('AD', 'J'), 
    'ADP': ('AD', 'P'), 
    'ADV': ('AD', 'V'), 
    'PART': ('P', 'ART'), 
    'PUNCT': ('P', 'UN')
    }
    
    # for mt0
    DOUBLE_LABELS_B = {
    'ADP': ('▁', 'ADP'), 
    'AUX': ('▁', 'AUX'), 
    'NUM': ('▁', 'NUM'), 
    'SYM': ('▁', 'SYM'), 
    }
    
    # for mistral
    DOUBLE_LABELS_C = {
    'ADJ': ('AD', 'J'), 
    'ADP': ('AD', 'P'), 
    'ADV': ('AD', 'V'), 
    }
    
    # for bloomz
    DOUBLE_LABELS_D = {
    'ADJ': ('AD', 'J'), 
    'ADP': ('A', 'DP'), 
    'ADV': ('AD', 'V'), 
    'AUX': ('A', 'UX')
    }
    
    MODEL2LABELS = {
        'meta-llama/Llama-2-13b-chat-hf': DOUBLE_LABELS_A,
        'meta-llama/Llama-2-7b-chat-hf': DOUBLE_LABELS_A,
        'bigscience/mt0-xxl': DOUBLE_LABELS_B,
        'bigscience/mt0-base': DOUBLE_LABELS_B,
        'google/flan-t5-xxl': DOUBLE_LABELS_B,
        'allenai/mtk-instruct-11b-def-pos': DOUBLE_LABELS_B,
        'allenai/tk-instruct-11b-def-pos': DOUBLE_LABELS_B,
        'teknium/OpenHermes-2.5-Mistral-7B': DOUBLE_LABELS_C,
        'mistralai/Mistral-7B-v0.1': DOUBLE_LABELS_C,
        'mistralai/Mistral-7B-Instruct-v0.2': DOUBLE_LABELS_C,
        'DAMO-NLP-MT/polylm-multialpaca-13b': DOUBLE_LABELS_C,
        'argilla/CapybaraHermes-2.5-Mistral-7B': DOUBLE_LABELS_C,
        'bigscience/bloomz-7b1': DOUBLE_LABELS_D
    }
    
    def __init__(self, tokenizer, label_list, max_seq_length, pattern_id: int = 0, verbalizer_file: str = None, model_id: str = None, have_instruction: bool = False, 
                do_predict_direct: bool = False, replace: bool = False):
        super().__init__(tokenizer, label_list, max_seq_length, pattern_id, verbalizer_file, model_id, have_instruction, do_predict_direct, replace)
        self.prompt = self.define_prompt()
        self.double_labels = self.MODEL2LABELS[self.model_id]
    
    def define_prompt(self):
        if self.pattern_id == 0:
            return ['Sentence: ', "\nIn the sentence, the part-of-speech tag of '", "' is a kind of", ' .\n']

    def get_single_prompt(self, example: InputExample, prompt_type='regular') -> str:
        if self.pattern_id == 0:
            if prompt_type == 'demon':
                return self.prompt[0] + example.text_a + self.prompt[1] + \
                    example.text_b + self.prompt[2] + ' ' + self.verbalize(example.label)[0] +self.prompt[3]
            elif prompt_type == 'regular' or 'mt' in self.model_id:
                return self.prompt[0] + example.text_a + self.prompt[1] + \
                    example.text_b + self.prompt[2]
            elif prompt_type == 'double':
                return self.prompt[0] + example.text_a + self.prompt[1] + \
                    example.text_b + self.prompt[2] + ' ' + example.label[0]
            
    
    def get_demon(self):
        demons = [
            InputExample(guid=0, text_a='And if you send me a story , that would be great !', text_b='if', label='SCONJ'),
            InputExample(guid=1, text_a="I 'll admit I was n't expecting much from this place , but they really did do a good job .", text_b='good', label='ADJ'),
            InputExample(guid=2, text_a="I do n't know . The girl shrugged once again .", text_b='girl', label='NOUN'),
            InputExample(guid=3, text_a="The dancers were falling back round a Polish agriculturalist who was teaching a gangling Englishman and two young Africans an Eastern European peasant dance .", text_b='around', label='ADP'),
            InputExample(guid=4, text_a="Antigua was awesome .", text_b="was", label="AUX"),
            InputExample(guid=5, text_a="The food is fresh and taste great .", text_b='the', label='DET'),
            InputExample(guid=6, text_a="Now I have wife and son .", text_b='Now', label='ADV'),
            InputExample(guid=7, text_a="However , this fruitful period was short-lived , as Greece suffered badly under the Ottoman Empire , only to recover in the 19th century as the capital of independent Greece .", text_b='suffered', label='VERB'),
            InputExample(guid=8, text_a="I survived it without a problem .", text_b='.', label='PUNCT'),
            InputExample(guid=9, text_a="The food is fresh and taste great .", text_b="and", label="CCONJ"),
            InputExample(guid=10, text_a="you can view at dresscod.com", text_b='dresscod.com', label='X'),
            InputExample(guid=11, text_a="I do n't know . The girl shrugged once again .", text_b="I", label="PRON"),
            InputExample(guid=12, text_a="I 'll admit I was n't expecting much from this place , but they really did do a good job .", text_b="n't", label="PART"),
            InputExample(guid=13, text_a="Antigua was awesome .", text_b="Antigua", label="PROPN"),
            InputExample(guid=14, text_a="The dancers were falling back round a Polish agriculturalist who was teaching a gangling Englishman and two young Africans an Eastern European peasant dance .", text_b="two", label="NUM"),
            InputExample(guid=15, text_a="Yes , the Cyclone is almost certain to lose strength as it surges over land .", text_b="Yes", label="INTJ"),
            InputExample(guid=16, text_a="----== Posted via Newsfeed.Com - Unlimited - Uncensored - Secure Usenet News ==----", text_b="----== ", label="SYM"),
        ]
        
        context = ''
        for demon in demons:
            context += self.get_single_prompt(demon, prompt_type='demon')
        
        return context
        
    def get_prompt(self, example, prompt_type, zero_shot=False):
        labels = 'POS tag set: adjective position verbal auxiliary coordinating determine interjection noun numeral particle pronoun property punctuation subordinating symbol verb other' \
            if self.replace else 'POS tag set: ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X'
        instruction = labels if self.have_instruction else ''
        context =  '' if zero_shot else self.get_demon()
        prompt = self.get_single_prompt(example, prompt_type=prompt_type)
        return instruction + context + prompt
    
    def verbalize(self, label) -> List[str]:
        # # mt0
        # if self.pattern_id == 0 or self.pattern_id==2:
        #     return UdposLLMPVP.VERBALIZER_A[label]
        # # bloomz
        # return UdposLLMPVP.VERBALIZER_B[label]
        if self.replace:
            return UdposLLMPVP.VERBALIZER_B[label]
        return UdposLLMPVP.VERBALIZER[label]
    

PVPS = {
    'udpos-llm': UdposLLMPVP,
}
