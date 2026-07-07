# Reader Schema

The reader schema is defined in `virtual_readers_copy.json` and mirrored in `Readers1-18.xlsx`.

## Factorial Design

The schema uses a full factorial design:

- 2 cognitive styles:
  - `logical`
  - `experiential`
- 3 reading motivations:
  - `practical`
  - `learning`
  - `entertainment`
- 3 prior-knowledge levels:
  - novice: `k_reader = 0.2`
  - mid/intermediate: `k_reader = 0.5`
  - expert: `k_reader = 0.8`

This gives 18 reader profiles in total.

## Naming Convention

Reader IDs use:

```text
{motivation_initial}-{style_initial}-{knowledge_initial}
```

For example:

- `P-L-E`: Practical/Play-oriented motivation depending on the profile label, Logical style, Entry/novice knowledge.
- `L-E-M`: Learning motivation, Experiential style, Mid/intermediate knowledge.
- `U-E-X`: Utility/practical motivation, Experiential style, Expert knowledge.

The exact profile label and persona are stored in `virtual_readers_copy.json`.

## Profile Fields

Each profile contains:

- `id`: compact reader ID.
- `label`: human-readable factor combination.
- `schema`: structured factor values, including `k_reader`, `cognitive_style`, and `reading_motivation`.
- `persona`: demographic and reading-context description used to guide adaptation.
- `expected_behavior`: expected baseline behavior and confound-risk notes.

These fields are used by `CLAP_batch_adapt.py` to condition text adaptation on reader characteristics.
