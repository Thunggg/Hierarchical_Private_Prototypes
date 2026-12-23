# Examples

- `example_config.yaml`: a minimal synthetic config (one ε, three seeds, HPP and flat PDC).
- `synthetic_data/make_synthetic_cache.py`: writes a synthetic feature cache in the exact on-disk format of the real caches (`docs/data_format.md`), labelled as synthetic.

```bash
python examples/synthetic_data/make_synthetic_cache.py --out examples/synthetic_data/cache
python -m hierarchical_private_prototype.cli demo --config examples/example_config.yaml --out outputs
```
