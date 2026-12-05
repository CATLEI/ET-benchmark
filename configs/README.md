# configs/

Layout for ET-dflow benchmark YAML.

## Layers

| Path | Role |
| --- | --- |
| `base.yaml`, `dev.yaml`, `test.yaml`, `prod.yaml` | Framework defaults / env overlays (`et_dflow.core.config`) |
| `algorithms.yaml`, `datasets.yaml` | Algorithm & dataset registries |
| `hybrid/` | Dataset-specific **run** configs (`et-dflow benchmark …`) |
| `protocol/` | Protocol batch YAMLs (Axis W/S/WS, Track B/C); generated |
| `examples/` | Local / external-image smoke examples (not protocol tables) |

## Hybrid runs

```bash
et-dflow benchmark configs/hybrid/aligned_model_sm70.yaml --output-dir ./results
et-dflow benchmark configs/hybrid/resire_vesicle.yaml --output-dir ./results
et-dflow benchmark configs/hybrid/ceo2_s5.yaml --output-dir ./results
et-dflow benchmark configs/hybrid/ucla_fept.yaml --output-dir ./results
et-dflow benchmark configs/hybrid/pdpt_coreshell.yaml --output-dir ./results
et-dflow benchmark configs/hybrid/ptni_measured.yaml --output-dir ./results
et-dflow benchmark configs/hybrid/batio3_measured.yaml --output-dir ./results
et-dflow benchmark configs/hybrid/phaset3m_co3o4.yaml --output-dir ./results
et-dflow benchmark configs/hybrid/mpea2.yaml --output-dir ./results
et-dflow benchmark configs/hybrid/hea1.yaml --output-dir ./results
et-dflow benchmark configs/hybrid/mea1.yaml --output-dir ./results
et-dflow benchmark configs/hybrid/metallic_glass.yaml --output-dir ./results
et-dflow benchmark configs/hybrid/resire_aragonite_coral.yaml --output-dir ./results
et-dflow benchmark configs/hybrid/resire_ta_thinfilm.yaml --output-dir ./results
```

## Protocol batches

Regenerate from the SM70 hybrid base (do not hand-edit generated files lightly):

```bash
PYTHONPATH=. python scripts/generate_protocol_configs.py \
  --base configs/hybrid/aligned_model_sm70.yaml
```

Submit:

```bash
et-dflow benchmark configs/protocol/axis_w_batch.yaml --output-dir ./results
et-dflow benchmark configs/protocol/axis_s_batch.yaml --output-dir ./results
et-dflow benchmark configs/protocol/axis_ws_batch.yaml --output-dir ./results
```

## Examples

```bash
et-dflow benchmark configs/examples/local_dflow_test.yaml
et-dflow benchmark configs/examples/dflow_benchmark_example.yaml
et-dflow benchmark configs/examples/benchmark_external.yaml
```

Native CPU `sirt` is not part of the algorithm set; use `astra_sirt` / `tigre_sirt` instead.
