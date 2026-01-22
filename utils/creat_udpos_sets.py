import pickle
import random
import os

udpos_dir = "download/udpos"

langs = []
test_files = []

file_names = os.listdir(udpos_dir)
    
for name in file_names:
    if name.startswith('test'):
        lang = name.split('.')[0][-2:]
        test_file = os.path.join(udpos_dir, name)
        langs.append(lang)
        test_files.append(test_file)

langs = sorted(langs)
test_files = sorted(test_files)

# read conll files
all_data = dict()

for lang, file_name in zip(langs, test_files):
    dataset = []
    with open(file_name, 'rt') as f:
        temp_tokens, temp_tags = [], []
        for line in f.readlines():
            if line == '\n':
                dataset.append((temp_tokens, temp_tokens))
                temp_tokens, temp_tags = [], []
            else:
                token, tag = line.strip().split()
                temp_tokens.append(token)
                temp_tags.append(tag)
    
    all_data[lang] = dataset

# extract subsets of test data
for k, v in all_data.items():
    output_file = f"download/udpos/subtest-{k}.pk"
    with open(output_file, 'wb') as f:
        if len(v) > 200:
            random.shuffle(v)
            v = v[:200]
        pickle.dump(v[:200], f)