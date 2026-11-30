# SDAR model code (vendored for CPU tests)

`modeling_sdar.py` and `configuration_sdar.py` are copied unchanged from the Hugging Face repository
[JetLM/SDAR-1.7B-Chat](https://huggingface.co/JetLM/SDAR-1.7B-Chat) at revision
`14fcc4b796f05b9a11aa565b2353199af757d079` (read 30 November 2026). The model card gives the licence as
Apache-2.0. SHA-256 of `modeling_sdar.py`: `1b274a20da0952ea3f2d07274669da8a94a70f6c3c1614366b4d8e5128c9eb7a`,
the same file that `code/sdar-check-2026-11-14` pinned.

The tests build a tiny SDAR with random weights from these files, so they run offline. GPU runs load the
real checkpoint with `trust_remote_code`, and `selfcorrect/sdar.py` checks that its modeling file has the
hash above.
