import unittest

import torch

from int4_inference.linear import Linear4bit, replace_llama_linears


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires NVIDIA CUDA")
class LinearTest(unittest.TestCase):
    def test_tiny_llama_forward_and_shared_head(self):
        from transformers import LlamaConfig, LlamaForCausalLM

        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            tie_word_embeddings=True,
        )).to(device="cuda", dtype=dtype).eval()
        with torch.inference_mode():
            self.assertEqual(replace_llama_linears(model), 7)
            self.assertIsInstance(model.model.layers[0].self_attn.q_proj, Linear4bit)
            self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
            ids = torch.tensor([[1, 2, 3]], device="cuda")
            logits = model(input_ids=ids, use_cache=False).logits
            self.assertEqual(logits.shape, (1, 3, 32))
            self.assertTrue(logits.isfinite().all().item())
