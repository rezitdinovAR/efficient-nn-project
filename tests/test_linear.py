import unittest

import torch

from int4_inference.linear import Linear4bit, quantize_model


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
            self.assertEqual(quantize_model(model), 7)
            self.assertIsInstance(model.model.layers[0].self_attn.q_proj, Linear4bit)
            self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
            ids = torch.tensor([[1, 2, 3]], device="cuda")
            logits = model(input_ids=ids, use_cache=True).logits
            self.assertEqual(logits.shape, (1, 3, 32))
            self.assertTrue(logits.isfinite().all().item())
            generated = model.generate(ids, max_new_tokens=2, min_new_tokens=2, do_sample=False,
                                       pad_token_id=0, attention_mask=torch.ones_like(ids))
            self.assertEqual(generated.shape, (1, 5))

    def test_state_bias_and_batch_dimensions(self):
        from int4_inference import dequantize

        for bias in (False, True):
            dense = torch.nn.Linear(35, 9, bias=bias, device="cuda", dtype=torch.bfloat16)
            layer = Linear4bit.from_linear(dense, 32)
            self.assertFalse(list(layer.parameters()))
            clone = Linear4bit(35, torch.empty_like(layer.packed), torch.empty_like(layer.scales),
                              None if not bias else torch.empty_like(layer.bias), 32)
            clone.load_state_dict(layer.state_dict())
            x = torch.randn(2, 3, 35, dtype=torch.bfloat16, device="cuda")
            for view in (x, x.flatten(0, 1)):
                expected = (view.float() @ dequantize(layer.packed, layer.scales, 35, 32).T).bfloat16()
                if bias:
                    expected += layer.bias
                torch.testing.assert_close(clone(view), expected, rtol=.01, atol=.005)
