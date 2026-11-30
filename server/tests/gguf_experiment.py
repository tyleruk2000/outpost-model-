"""Experimental GGUF candidates, confined to the independent runtime check."""

import gguf

from modellab.tokenisers.char import CharTokeniser


def byte_alphabet():
    """Map all bytes to the printable characters used in GPT-2's GGUF vocabulary."""
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    escaped = iter(range(256, 512))
    return [chr(b) if b in direct else chr(next(escaped)) for b in range(256)]


def add_vocabulary(writer, tokeniser, candidate):
    """Express this checkpoint’s own vocabulary using one candidate runtime schema."""
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    if isinstance(tokeniser, CharTokeniser):
        tokens = ["<unk>", *tokeniser.chars]
        if candidate == "rwkv":
            writer.add_tokenizer_model("rwkv")
            writer.add_token_list(["".join(f"\\x{b:02x}" for b in t.encode()) for t in tokens])
        elif candidate == "unigram":
            writer.add_tokenizer_model("t5")
            writer.add_add_space_prefix(False)
            writer.add_remove_extra_whitespaces(False)
            writer.add_token_list(["▁" if t == " " else t for t in tokens])
            writer.add_token_scores([0.0] * len(tokens))
        elif candidate == "soprano":
            writer.add_tokenizer_model("gpt2")
            writer.add_tokenizer_pre("soprano")
            writer.add_token_list(tokens)
            # The writer requires a non-empty array. The empty/empty pair cannot merge any symbols.
            writer.add_token_merges([""])
        else:
            raise ValueError(candidate)
        writer.add_unk_token_id(0)
        writer.add_token_types([gguf.TokenType.UNKNOWN] + [gguf.TokenType.NORMAL] * len(tokeniser.chars))
        return
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre(candidate)
    tokens = byte_alphabet()
    merges = []
    for merge in tokeniser.merges:
        left, right = tokens[merge["left"]["id"]], tokens[merge["right"]["id"]]
        merges.append(f"{left} {right}")
        tokens.append(left + right)
    writer.add_token_list(tokens)
    writer.add_token_types([gguf.TokenType.NORMAL] * len(tokens))
    writer.add_token_merges(merges)


def write_candidate(path, loaded, candidate):
    """Store the actual learned FP32 tables and projections under GPT-2 tensor names."""
    model, config = loaded.model, loaded.config
    writer = gguf.GGUFWriter(path, "gpt2")
    writer.add_name("Model lab runtime experiment")
    writer.add_context_length(config.block_size)
    writer.add_embedding_length(config.n_embd)
    writer.add_block_count(config.n_layer)
    writer.add_head_count(config.n_head)
    writer.add_feed_forward_length(config.n_embd * 4)
    writer.add_layer_norm_eps(model.ln_f.eps)
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)
    add_vocabulary(writer, loaded.tokeniser, candidate)
    tables = {"token_embd": model.tok_emb, "position_embd": model.pos_emb, "output_norm": model.ln_f}
    for index, block in enumerate(model.blocks):
        for name, module in (("attn_norm", block.ln_1), ("attn_qkv", block.attn.qkv),
                             ("attn_output", block.attn.proj), ("ffn_norm", block.ln_2),
                             ("ffn_up", block.mlp.fc), ("ffn_down", block.mlp.proj)):
            tables[f"blk.{index}.{name}"] = module
    for name, module in tables.items():
        for parameter, tensor in module.named_parameters():
            writer.add_tensor(f"{name}.{parameter}", tensor.detach().cpu().numpy())
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
