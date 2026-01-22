# coding=utf-8
# Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team.
# Copyright (c) 2018, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" XNLI utils (dataset loading and evaluation) """

import logging
import os
import random
import pickle

from transformers import DataProcessor
from .utils import InputExample

logger = logging.getLogger(__name__)


class UdposProcessor(DataProcessor):
    """Processor for the XNLI dataset.
    Adapted from https://github.com/google-research/bert/blob/f39e881b169b9d53bea03d2d341b31707a6c052b/run_classifier.py#L207"""

    def __init__(self):
        pass

    def get_examples(self, data_dir, language='en', split='test'):
        """See base class."""
        total_examples = []
        for lg in language.split(','):
            data_file = os.path.join(data_dir, "sub{}-{}.pk".format(split, lg))
            with open(data_file, 'rb') as f:
                examples = pickle.load(f)
        
            reformulated_examples=[]
            index=0
            for tokens, tags in examples:
                sent = ' '.join('%s' % item for item in tokens)
                for (i, token) in enumerate(tokens):
                    guid = "%s-%s-%s" % (split, lg, index)
                    index += 1
                    text_b = token
                    label = tags[i]
                    assert isinstance(sent, str) and isinstance(text_b, str) and isinstance(label, str)
                    reformulated_examples.append(InputExample(guid=guid, text_a=sent, idx=index, 
                                                                text_b=text_b, label=label, language=lg))
        
        total_examples.extend(reformulated_examples)
        
        return total_examples

    def get_labels(self):
        """See base class."""
        return ["ADJ",
                "ADP",
                "ADV",
                "AUX",
                "CCONJ",
                "DET",
                "INTJ",
                "NOUN",
                "NUM",
                "PART",
                "PRON",
                "PROPN",
                "PUNCT",
                "SCONJ",
                "SYM",
                "VERB",
                "X"]


udpos_processors = {
    "udpos": UdposProcessor,
}

udpos_tasks_num_labels = {
    "udpos": 17,
}
