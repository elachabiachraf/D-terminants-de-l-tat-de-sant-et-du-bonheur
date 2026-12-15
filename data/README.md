# Data

The analysis uses an extract of a 2010 French health survey (2,667 respondents, 27 variables) provided by the university for the course. The variable names match IRDES's ESPS survey (Enquête Santé et Protection Sociale).

The microdata is **not included** in this repository because it is distributed under a user agreement. To run the code, place the file here:

```
data/raw/2010_base1.dta
```

Variables used:

| Variable | Description |
|---|---|
| `etasante` | Self-rated health, 1 very good to 5 very poor |
| `imc` | Body mass index |
| `age` | Age |
| `fume` | Smoking, 1 daily, 2 occasionally, 3 never |
| `vugene` | Saw a GP in the last 12 months, 1 yes, 2 no |
| `nerveu` | Felt nervous in the last 4 weeks, 1 all the time to 5 never |
| `decourag` | Felt discouraged in the last 4 weeks, 1 all the time to 5 never |
| `heureux` | Felt happy in the last 4 weeks, 1 all the time to 5 never |
| `etatleg` | Marital status (used for the sample restriction) |
| `revucinsee` | Income per consumption unit (not used: more than 5% missing) |
