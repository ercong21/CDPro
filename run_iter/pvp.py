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

    def __init__(self, tokenizer, label_list,  max_seq_length, pattern_id: int = 0, verbalizer_file: str = None, 
                model_id: str = None, have_instruction: bool = False, zero_shot: bool = False):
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
        self.zero_shot = zero_shot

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


    def encode_direct(self, example: InputExample, priming: bool = False, labeled: bool = False,
                max_length = None, prompt_type='regular', do_predict_direct=False) -> List[int]:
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
        prompt = self.get_prompt(example, prompt_type)
        # print(prompts[0])
        
        # if example.guid.split('-')[-1] == '10':
        #     logger.info("Prompt examples: ")
        #     logger.info(prompt)
        if max_length:
            inputs = tokenizer(prompt, return_tensors="pt", padding='max_length', max_length=max_length, truncation=True)
        else:
            inputs = tokenizer(prompt, return_tensors="pt", padding='max_length', max_length=self.max_seq_length, truncation=True)
        

        batch = {'input_ids': inputs['input_ids'], 'attention_mask': inputs['attention_mask']}
        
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
                verbalizer_id = get_verbalization_ids(verbalizer, self.tokenizer, force_single_token=True, prompt_type=prompt_type, model_id=self.model_id)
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
    'ADJ': ['AD'],
    'ADP': ['AD'],
    'ADV': ['AD'],
    'AUX': ['A'],
    'CCONJ': ['C'],
    'DET': ['D'],
    'INTJ': ['INT'],
    'NOUN': ['NO'],
    'NUM': ['N'],
    'PART': ['PART'],
    'PRON': ['PR'],
    'PROPN': ['PRO'],
    'PUNCT': ['P'],
    'SCONJ': ['S'],
    'SYM': ['SY'],
    'VERB': ['VER'],
    'X': ['X'],
    'J': ['J'] ,
    'P': ['P'] ,
    'V': ['V'] ,
    'ART': ['ART'] ,
    'UN': ['UN'] ,
    'DP': ['DP'] ,
    'UX': ['UX'] ,
    }

    # Verbalizer for bloomz models
    VERBALIZER_B = {
    'ADJ': ['ADJ'],
    'ADP': ['ADP'],
    'ADV': ['ADV'],
    'AUX': ['AUX'],
    'CCONJ': ['CCONJ'],
    'DET': ['DET'],
    'INTJ': ['INTJ'],
    'NOUN': ['NOUN'],
    'NUM': ['NUM'],
    'PART': ['PART'],
    'PRON': ['PRON'],
    'PROPN': ['PROPN'],
    'PUNCT': ['PUNCT'],
    'SCONJ': ['SCONJ'],
    'SYM': ['SYM'],
    'VERB': ['VERB'],
    'X': ['X'],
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
    
    # TODO: change keys to model_ids
    MODEL2LABELS = {
        'meta-llama/Llama-2-13b-chat-hf': DOUBLE_LABELS_A,
        'meta-llama/Llama-2-7b-chat-hf': DOUBLE_LABELS_A,
        'bigscience/mt0-xxl': DOUBLE_LABELS_B,
        'bigscience/mt0-base': DOUBLE_LABELS_B,
        'allenai/mtk-instruct-11b-def-pos': DOUBLE_LABELS_B,
        'teknium/OpenHermes-2.5-Mistral-7B': DOUBLE_LABELS_C,
        'bigscience/bloomz-7b1': DOUBLE_LABELS_D
    }
    
    def __init__(self, tokenizer, label_list, max_seq_length, pattern_id: int = 0, verbalizer_file: str = None, 
                model_id: str = None, have_instruction: bool = False, zero_shot: bool = False):
        super().__init__(tokenizer, label_list, max_seq_length, pattern_id, verbalizer_file, 
                        model_id, have_instruction, zero_shot)
        self.prompt = self.define_prompt()
        self.double_labels = self.MODEL2LABELS[self.model_id]
    
    def define_prompt(self):
        if self.pattern_id == 0:
            return ['Context: ', "\nTagged: ", "\n"]
        
    @staticmethod
    def set_context(example):
        return ' '.join(example.text_a)
    
    @staticmethod
    def set_tagged(example, prompt_type):
        if prompt_type == 'demon':
            return ' '.join([f'{example.text_a[i]}_{example.text_b[i]}' 
                            for i in range(len(example.text_a))])
        elif prompt_type == 'regular':
            return ' '.join([f'{example.text_a[i]}_{example.label[i]}' 
                            for i in range(len(example.label))]) + f' {example.text_a[example.idx]}_'
        elif prompt_type == 'double':
            return ' '.join([f'{example.text_a[i]}_{example.label[i]}' 
                            for i in range(example.idx)]) + \
                                f' {example.text_a[example.idx]}_{example.label[-1][0]}'

    def get_single_prompt(self, example: InputExample, prompt_type='regular') -> str:
        if self.pattern_id == 0:
            if prompt_type == 'demon':
                return self.prompt[0] + self.set_context(example) + self.prompt[1] + \
                    self.set_tagged(example, prompt_type) + self.prompt[2]
            elif prompt_type == 'regular' or prompt_type=='double':
                return self.prompt[0] + self.set_context(example) + self.prompt[1] + \
                    self.set_tagged(example, prompt_type)
            

    def get_demon(self):
        demons = [
            InputExample(guid=0, text_a=['Chahine', 'said', 'her', 'immediate', 'family', 'spent', 'about', '$', '20,000', 'to', 'return', 'to', 'Detroit', 'via', 'Syria', 'and', 'Jordan', '.'],\
                text_b=['PROPN', 'VERB', 'PRON', 'ADJ', 'NOUN', 'VERB', 'ADV', 'SYM', 'NUM', 'PART', 'VERB', 'ADP', 'PROPN', 'ADP', 'PROPN', 'CCONJ', 'PROPN', 'PUNCT'], label=''),
            InputExample(guid=1, text_a=['Welcome', 'Darin', '!'], text_b=['INTJ', 'PROPN', 'PUNCT'], label=''),
            InputExample(guid=2, text_a=['you', 'can', 'view', 'at', 'dresscod.com'], text_b=['PRON', 'AUX', 'VERB', 'ADP', 'X'], label=''),
            InputExample(guid=3, text_a=['He', 'could', 'be', 'killed', 'years', 'ago', 'and', 'the', 'israelians', 'have', 'all', 'the', 'reasons', ',', 'since', 'he', 'founded', 'and', 'he', 'is', 'the', 'spiritual', 'leader', 'of', 'Hamas', ',', 'but', 'they', 'did', "n't", '.'], \
                text_b=['PRON', 'AUX', 'AUX', 'VERB', 'NOUN', 'ADV', 'CCONJ', 'DET', 'PROPN', 'VERB', 'DET', 'DET', 'NOUN', 'PUNCT', 'SCONJ', 'PRON', 'VERB', 'CCONJ', 'PRON', 'AUX', 'DET', 'ADJ', 'NOUN', 'ADP', 'PROPN', 'PUNCT', 'CCONJ', 'PRON', 'VERB', 'PART', 'PUNCT'], label=''),
            InputExample(guid=4, text_a=['Now', 'I', 'have', 'wife', 'and', 'son', '.'], text_b=['ADV', 'PRON', 'VERB', 'NOUN', 'CCONJ', 'NOUN', 'PUNCT'], label=''),
            InputExample(guid=5, text_a=['In', 'the', 'eastern', 'city', 'of', 'Baqubah', ',', 'guerrillas', 'detonated', 'a', 'car', 'bomb', 'outside', 'a', 'police', 'station', ',', 'killing', 'several', 'people', '.'], text_b=['ADP', 'DET', 'ADJ', 'NOUN', 'ADP', 'PROPN', 'PUNCT', 'NOUN', 'VERB', 'DET', 'NOUN', 'NOUN', 'ADP', 'DET', 'NOUN', 'NOUN', 'PUNCT', 'VERB', 'ADJ', 'NOUN', 'PUNCT'], label=''),
            InputExample(guid=6, text_a=['The', 'US', 'lost', 'yet', 'another', 'helicopter', 'to', 'hostile', 'fire', 'near', 'Habbaniyah', 'in', 'the', 'Sunni', 'heartland', ',', 'but', 'this', 'time', 'the', 'crew', 'was', 'safe', '.'], text_b=['DET', 'PROPN', 'VERB', 'ADV', 'DET', 'NOUN', 'ADP', 'ADJ', 'NOUN', 'ADP', 'PROPN', 'ADP', 'DET', 'ADJ', 'NOUN', 'PUNCT', 'CCONJ', 'DET', 'NOUN', 'DET', 'NOUN', 'AUX', 'ADJ', 'PUNCT'], label=''),
            InputExample(guid=7, text_a=['In', 'Fallujah', ',', 'hundreds', 'of', 'demonstrators', 'came', 'out', 'against', 'US', 'troops', 'when', 'they', 'briefly', 'arrested', 'a', 'yound', 'newlywed', 'bride', '.'], text_b=['ADP', 'PROPN', 'PUNCT', 'NOUN', 'ADP', 'NOUN', 'VERB', 'ADV', 'ADP', 'PROPN', 'NOUN', 'ADV', 'PRON', 'ADV', 'VERB', 'DET', 'ADJ', 'ADJ', 'NOUN', 'PUNCT'], label=''),
            InputExample(guid=8, text_a=['(', 'I', 'hope', 'that', 'the', 'US', 'army', 'got', 'an', 'enormous', 'amount', 'of', 'information', 'from', 'her', 'relatives', ',', 'because', 'otherwise', 'this', 'move', 'was', 'a', 'bad', ',', 'bad', 'tradeoff', ')', '.'], text_b=['PUNCT', 'PRON', 'VERB', 'SCONJ', 'DET', 'PROPN', 'NOUN', 'VERB', 'DET', 'ADJ', 'NOUN', 'ADP', 'NOUN', 'ADP', 'PRON', 'NOUN', 'PUNCT', 'SCONJ', 'ADV', 'DET', 'NOUN', 'AUX', 'DET', 'ADJ', 'PUNCT', 'ADJ', 'NOUN', 'PUNCT', 'PUNCT'], label=''),
            InputExample(guid=9, text_a=['The', 'US', 'troops', 'fired', 'into', 'the', 'hostile', 'crowd', ',', 'killing', '4', '.'], text_b=['DET', 'PROPN', 'NOUN', 'VERB', 'ADP', 'DET', 'ADJ', 'NOUN', 'PUNCT', 'VERB', 'NUM', 'PUNCT'], label=''),
            InputExample(guid=10, text_a=['It', 'seems', 'clear', 'to', 'me', 'that', 'the', 'manhunt', 'for', 'high', 'Baath', 'officials', 'in', 'the', 'Sunni', 'heartland', 'is', 'being', 'done', 'wrong', ',', 'or', 'at', 'least', 'in', 'ways', 'that', 'are', 'bad', 'for', 'US', 'standing', 'with', 'local', 'Iraqis', '.'], text_b=['PRON', 'VERB', 'ADJ', 'ADP', 'PRON', 'SCONJ', 'DET', 'NOUN', 'ADP', 'ADJ', 'PROPN', 'NOUN', 'ADP', 'DET', 'ADJ', 'NOUN', 'AUX', 'AUX', 'VERB', 'ADV', 'PUNCT', 'CCONJ', 'ADV', 'ADV', 'ADP', 'NOUN', 'PRON', 'AUX', 'ADJ', 'ADP', 'PROPN', 'NOUN', 'ADP', 'ADJ', 'PROPN', 'PUNCT'], label=''),
            InputExample(guid=11, text_a=['Google', 'has', 'finally', 'had', 'an', 'analyst', 'day', '--', 'a', 'chance', 'to', 'present', 'the', 'company', "'s", 'story', 'to', 'the', '(', 'miniscule', 'number', 'of', ')', 'people', 'who', 'have', "n't", 'heard', 'it', '.'], text_b=['PROPN', 'AUX', 'ADV', 'VERB', 'DET', 'NOUN', 'NOUN', 'PUNCT', 'DET', 'NOUN', 'PART', 'VERB', 'DET', 'NOUN', 'PART', 'NOUN', 'ADP', 'DET', 'PUNCT', 'ADJ', 'NOUN', 'ADP', 'PUNCT', 'NOUN', 'PRON', 'AUX', 'PART', 'VERB', 'PRON', 'PUNCT'], label=''),
            InputExample(guid=12, text_a=['Usually', ',', 'these', 'are', 'just', 'a', 'chance', 'for', 'the', 'suckups', 'to', 'suck', 'up', ',', 'but', 'this', 'time', 'people', 'are', 'actually', 'concerned', 'about', 'the', 'company', "'s", 'plans', '.'], text_b=['ADV', 'PUNCT', 'PRON', 'AUX', 'ADV', 'DET', 'NOUN', 'SCONJ', 'DET', 'NOUN', 'PART', 'VERB', 'ADP', 'PUNCT', 'CCONJ', 'DET', 'NOUN', 'NOUN', 'AUX', 'ADV', 'ADJ', 'ADP', 'DET', 'NOUN', 'PART', 'NOUN', 'PUNCT'], label=''),
            InputExample(guid=13, text_a=['They', 'work', 'on', 'Wall', 'Street', ',', 'after', 'all', ',', 'so', 'when', 'they', 'hear', 'a', 'company', "who's", 'stated', 'goals', 'include', '"', 'Do', "n't", 'be', 'evil', ',', '"', 'they', 'imagine', 'a', 'company', "who's", 'eventually', 'history', 'will', 'be', '"', 'Do', "n't", 'be', 'profitable', '.', '"'], text_b=['PRON', 'VERB', 'ADP', 'PROPN', 'PROPN', 'PUNCT', 'ADV', 'ADV', 'PUNCT', 'ADV', 'ADV', 'PRON', 'VERB', 'DET', 'NOUN', 'PRON', 'VERB', 'NOUN', 'VERB', 'PUNCT', 'AUX', 'PART', 'AUX', 'ADJ', 'PUNCT', 'PUNCT', 'PRON', 'VERB', 'DET', 'NOUN', 'PRON', 'ADJ', 'NOUN', 'AUX', 'VERB', 'PUNCT', 'AUX', 'PART', 'AUX', 'ADJ', 'PUNCT', 'PUNCT'], label=''),
            InputExample(guid=14, text_a=['It', "'s", 'not', 'quite', 'as', 'freewheeling', 'an', 'environment', 'as', 'you', "'d", 'imagine', ':', 'Sergey', 'Brin', 'has', 'actually', 'created', 'a', 'mathematical', "'", 'proof', "'", 'that', 'the', 'company', "'s", 'self', '-', 'driven', 'research', 'strategy', ',', 'which', 'gives', 'employees', 'one', 'day', 'a', 'week', 'to', 'do', 'research', 'projects', 'on', 'their', 'own', ',', 'is', 'a', 'good', ',', 'respectable', 'idea', '.'], text_b=['PRON', 'AUX', 'PART', 'ADV', 'ADV', 'ADJ', 'DET', 'NOUN', 'SCONJ', 'PRON', 'AUX', 'VERB', 'PUNCT', 'PROPN', 'PROPN', 'AUX', 'ADV', 'VERB', 'DET', 'ADJ', 'PUNCT', 'NOUN', 'PUNCT', 'SCONJ', 'DET', 'NOUN', 'PART', 'NOUN', 'PUNCT', 'VERB', 'NOUN', 'NOUN', 'PUNCT', 'PRON', 'VERB', 'NOUN', 'NUM', 'NOUN', 'DET', 'NOUN', 'PART', 'VERB', 'NOUN', 'NOUN', 'ADP', 'PRON', 'ADJ', 'PUNCT', 'AUX', 'DET', 'ADJ', 'PUNCT', 'ADJ', 'NOUN', 'PUNCT'], label=''),
            InputExample(guid=15, text_a=['Read', 'the', 'entire', 'article', ';', 'there', "'s", 'a', 'punchline', ',', 'too', '.'], text_b=['VERB', 'DET', 'ADJ', 'NOUN', 'PUNCT', 'PRON', 'VERB', 'DET', 'NOUN', 'PUNCT', 'ADV', 'PUNCT'], label=''),
            InputExample(guid=16, text_a=['My', 'opinion', 'piece', 'on', 'the', 'implications', 'of', 'Arafat', "'s", 'passing', 'for', 'al', '-', 'Qaeda', 'has', 'appeared', 'at', 'Newsday', '.'], text_b=['PRON', 'NOUN', 'NOUN', 'ADP', 'DET', 'NOUN', 'ADP', 'PROPN', 'PART', 'NOUN', 'ADP', 'PROPN', 'PUNCT', 'PROPN', 'AUX', 'VERB', 'ADP', 'PROPN', 'PUNCT'], label=''),
        ]
        
        context = ''
        for demon in demons:
            context += self.get_single_prompt(demon, prompt_type='demon')
        
        return context
        
    def get_prompt(self, example, prompt_type):
        instruction = \
            'POS tag set: ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X' \
                if self.have_instruction else ''
        context = '' if self.zero_shot else self.get_demon()
        prompt = self.get_single_prompt(example, prompt_type=prompt_type)
        return instruction + context + prompt
    
    def verbalize(self, label) -> List[str]:
        if 'bloom' in self.model_id:
            return UdposLLMPVP.VERBALIZER_B[label]
        return UdposLLMPVP.VERBALIZER[label]

PVPS = {
    'udpos-llm': UdposLLMPVP
}
