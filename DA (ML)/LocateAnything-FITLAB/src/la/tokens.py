# Verification against the released tokenizer (2026-10-17, foundation step):
#   Checked every id below against models/LocateAnything-3B/added_tokens.json,
#   config.json (box/ref/coord/none/null/switch/text_mask ids, vocab_size) and
#   AutoTokenizer (Qwen2TokenizerFast, len 152681). All ids match; no value changed.
#   NOTE on NONE_WORD: config.json sets none_token_id = 4064, which is what
#   generate_utils.py uses, but id 4064 decodes to "None" (capital N). The lowercase
#   word "none" is id 6697 and " none" is 6857; tokenizer.encode("<box>none</box>")
#   gives [151668, 6697, 151669]. So the model's empty answer decodes as
#   "<box>None</box>"; text-level parsers must accept "None" (resolves SPEC R6).
"""Token ids of LocateAnything-3B (fixed by the released tokenizer)."""
BOX_START = 151668        # <box>
BOX_END = 151669          # </box>
REF_START = 151672        # <ref>
REF_END = 151673          # </ref>
TEXT_MASK = 151676        # <text_mask>
COORD_START = 151677      # <0>
COORD_END = 152677        # <1000>
NULL = 152678             # <null>
SWITCH = 152679           # <switch> (unused by generate)
CAT_SEP = 152680          # </c>
IM_END = 151645           # <|im_end|>
IMG_CONTEXT = 151665      # <IMG_CONTEXT>
NONE_WORD = 4064          # "none" (base BPE; VERIFY decode in P0)
VOCAB_SIZE = 152681
N_BINS = 1001             # bins 0..1000
BLOCK_SIZE = 6

def is_coord(tok: int) -> bool:
    return COORD_START <= tok <= COORD_END

def coord_to_bin(tok: int) -> int:
    return tok - COORD_START

def bin_to_coord(b: int) -> int:
    if not 0 <= b <= 1000:
        raise ValueError(b)
    return COORD_START + b

STRUCT_TOKENS = frozenset({BOX_START, BOX_END, REF_START, REF_END, NULL, CAT_SEP, IM_END, NONE_WORD})
