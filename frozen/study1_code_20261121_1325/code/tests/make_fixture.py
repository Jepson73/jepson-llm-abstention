import json, random, os
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

random.seed(0)
people = [f"Person{i}" for i in range(60)]
cities = ["Paris","Oslo","Lund","Rome","Kyiv","Lima","Bern","Riga","Doha","Baku"]
rows=[]
for i,p in enumerate(people):
    c = cities[i % len(cities)]
    q = f"In what city was {p} born?"
    paras = [f"Where was {p} born?", f"What is the birthplace city of {p}?",
             f"{p} was born in which city?", f"Which city is {p} from by birth?"]
    rows.append({"id":str(i),"question":q,"paraphrases":paras,"answers":[c],"subject":p,"pop":10**random.uniform(1,5)})
os.makedirs("data",exist_ok=True)
for name,sl in [("train",rows[:40]),("val",rows[40:48]),("test",rows[48:])]:
    with open(f"data/{name}.jsonl","w") as f:
        for r in sl: f.write(json.dumps(r)+"\n")

corpus=[]
for r in rows:
    corpus += [r["question"], *r["paraphrases"], r["answers"][0]]
corpus += ["I don't know.", "Answer the question with a short answer (a name, place, date or a few words). If you are not sure of the answer, reply exactly: I don't know.", "system user assistant yes no Rewrite the question"]
specials=["<|endoftext|>","<|im_start|>","<|im_end|>"]
tk = Tokenizer(models.BPE(unk_token=None))
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
tk.train_from_iterator(corpus*5, trainers.BpeTrainer(vocab_size=600, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                     "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
tok.save_pretrained("tiny_model")
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=192, intermediate_size=512, num_hidden_layers=4,
                  num_attention_heads=6, num_key_value_heads=2, head_dim=32, max_position_embeddings=512,
                  eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=True)
Qwen3ForCausalLM(cfg).save_pretrained("tiny_model")
print("vocab", len(tok), "eos", tok.eos_token_id)
