"""FlashDeBERTa kernels for OmniDeBERTa vs the model's own transformers code (loaded with trust_remote_code)."""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

transformers = pytest.importorskip("transformers")
from flashdeberta import flashify, is_flash, unflashify  # noqa: E402

REPO = "knowledgator/OmniDeBERTa-100M-A30M-Embedder"


@pytest.fixture(scope="module")
def processor():
    try:
        return transformers.AutoProcessor.from_pretrained(REPO, trust_remote_code=True, backend="pil")
    except Exception as error:  # no network or no access to the Hub
        pytest.skip(f"cannot load {REPO}: {error}")


def make_model(dtype=torch.float32, seed=0, **overrides):
    """A small randomly initialised OmniDeBERTa built from the checkpoint's remote code."""
    config = transformers.AutoConfig.from_pretrained(REPO, trust_remote_code=True)
    small = dict(hidden_size=128, num_attention_heads=2, intermediate_size=256, num_hidden_layers=4,
                 relative_2d_layers=[1, 3], projection_dim=128)
    for key, value in {**small, **overrides}.items():
        setattr(config, key, value)
    torch.manual_seed(seed)
    model = transformers.AutoModel.from_config(config, trust_remote_code=True)
    return model.to("cuda", dtype).eval()


def make_inputs(processor):
    rng = np.random.default_rng(0)
    image = (rng.random((256, 256, 3)) * 255).astype(np.uint8)
    clip = rng.standard_normal(16000 * 3).astype(np.float32) * 0.1
    return {
        "text": processor(text=["a cat on a sofa " * 40, "hi"], return_tensors="pt", padding=True),
        "image": processor(images=[image, image[::-1].copy()], return_tensors="pt"),
        "audio": processor(audio=[clip, clip[:20000]], return_tensors="pt", padding=True),
        "mixed": processor(images=[image, image], audio=[clip, clip[:9000]], text=["two cats", "a room"],
                           return_tensors="pt", padding=True),
    }


def rel_err(a, b, mask):
    a, b = a.double() * mask[..., None], b.double() * mask[..., None]
    return ((a - b).norm() / b.norm()).item()


def run(model, batch):
    model.zero_grad()
    out = model(**batch)
    hidden = out.last_hidden_state * batch["attention_mask"][..., None]
    (hidden.float() * torch.linspace(-1, 1, hidden.shape[-1], device="cuda")).sum().backward()
    grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    return out.last_hidden_state.detach(), out.pooler_output.detach(), grads


@pytest.mark.parametrize("kind", ["text", "image", "audio", "mixed"])
def test_matches_transformers(processor, kind):
    batch = make_inputs(processor)[kind].to("cuda")
    model = make_model()
    ref_hidden, ref_pooled, ref_grads = run(model, batch)
    flashify(model)
    hidden, pooled, grads = run(model, batch)
    assert rel_err(hidden, ref_hidden, batch["attention_mask"]) < 1e-4
    assert torch.allclose(pooled, ref_pooled, atol=1e-4)
    # the key bias and the bias of the relative-embedding LayerNorm get no gradient in exact arithmetic (softmax is
    # shift invariant and the position keys are centred), so their rounding noise is skipped
    scale = max(g.norm() for g in ref_grads.values())
    for name, g in ref_grads.items():
        if g.norm() > 1e-6 * scale:
            assert ((grads[name] - g).norm() / g.norm()).item() < 1e-3, name


def test_fp16_scores_beyond_half_range(processor):
    """Checkpoints trained in bf16 can have q.k beyond 65504; fp16 must stay finite and match."""
    batch = make_inputs(processor)["mixed"].to("cuda")
    model = make_model(torch.float16)
    with torch.no_grad():
        for layer in model.encoder.layer:
            layer.attention.self.query_proj.weight.mul_(40)
            layer.attention.self.key_proj.weight.mul_(40)
        reference = model(**batch).last_hidden_state
        flashify(model)
        hidden = model(**batch).last_hidden_state
    assert torch.isfinite(reference).all() and torch.isfinite(hidden).all()
    assert rel_err(hidden, reference, batch["attention_mask"]) < 2e-2


def test_hidden_states_and_unflashify(processor):
    batch = make_inputs(processor)["mixed"].to("cuda")
    model = make_model()
    mask = batch["attention_mask"][..., None]
    with torch.no_grad():
        reference = model(**batch, output_hidden_states=True).hidden_states
        flashify(model)
        assert is_flash(model)
        hidden = model(**batch, output_hidden_states=True).hidden_states
        assert len(hidden) == len(reference) == model.config.num_hidden_layers + 1
        for a, b in zip(hidden, reference):
            assert torch.allclose(a * mask, b * mask, atol=1e-4)
        unflashify(model)
        assert not is_flash(model)
        assert torch.equal(model(**batch).last_hidden_state, model(**batch).last_hidden_state)


def test_left_padding_is_rejected(processor):
    batch = make_inputs(processor)["text"].to("cuda")
    batch["attention_mask"] = batch["attention_mask"].flip(-1)
    model = flashify(make_model())
    with pytest.raises(ValueError, match="right padding"):
        model(**batch)


def test_save_pretrained_writes_a_plain_checkpoint(processor, tmp_path):
    batch = make_inputs(processor)["mixed"].to("cuda")
    model = flashify(make_model())
    model.save_pretrained(tmp_path)
    reloaded = transformers.AutoModel.from_pretrained(tmp_path, trust_remote_code=True).to("cuda").eval()
    assert not is_flash(reloaded) and type(reloaded).__name__ == "OmniDebertaModel"
    with torch.no_grad():
        assert torch.allclose(reloaded(**batch).pooler_output, model(**batch).pooler_output, atol=1e-4)
