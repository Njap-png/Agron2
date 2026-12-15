## Summary

- 

## Why

- 

## Verification

- [ ] `python -m compileall -q core training data evaluation tests`
- [ ] `python -m pytest -q`
- [ ] `ruff check .`
- [ ] `mypy`
- [ ] `bandit -r core training data evaluation -ll`
- [ ] `pip-audit -r requirements.txt`

## Risk and compatibility

- 

## Data, privacy, and security

- [ ] No secrets, private user data, or unreviewed datasets added.
- [ ] Dataset provenance and permission requirements remain enforced.

## Documentation

- [ ] Relevant README/docs/config references updated.
- [ ] Remaining limitations recorded.
