**test: micro F1 by group** (strict; scores averaged over the outputs of each system - Baseline: 3; Pre-LN: 3; + copy + EntitySwap: 3; Final (vote, constrained): 1)

*By number of gold triples per text: 1, 2, 3 or more*

| Triples | texts | Baseline | Pre-LN | + copy + EntitySwap | Final (vote, constrained) |
|---|---|---|---|---|---|
| 1 | 1,013 | 0.025 | 0.050 | 0.257 | 0.334 |
| 2 | 1,026 | 0.189 | 0.263 | 0.401 | 0.501 |
| ≥ 3 | 3,111 | 0.263 | 0.337 | 0.402 | 0.499 |

*By number of gold triples per text, one row per count*

| Triples | texts | Baseline | Pre-LN | + copy + EntitySwap | Final (vote, constrained) |
|---|---|---|---|---|---|
| 1 | 1,013 | 0.025 | 0.050 | 0.257 | 0.334 |
| 2 | 1,026 | 0.189 | 0.263 | 0.401 | 0.501 |
| 3 | 1,039 | 0.211 | 0.273 | 0.360 | 0.460 |
| 4 | 889 | 0.226 | 0.282 | 0.360 | 0.457 |
| 5 | 627 | 0.256 | 0.336 | 0.396 | 0.495 |
| 6 | 325 | 0.327 | 0.412 | 0.452 | 0.546 |
| 7 | 231 | 0.425 | 0.525 | 0.541 | 0.626 |

*Categories seen and not seen in train*

| Categories | texts | Baseline | Pre-LN | + copy + EntitySwap | Final (vote, constrained) |
|---|---|---|---|---|---|
| seen | 2,789 | 0.414 | 0.524 | 0.610 | 0.680 |
| unseen | 2,361 | 0.003 | 0.009 | 0.094 | 0.136 |

*By category*

| Category | texts | Baseline | Pre-LN | + copy + EntitySwap | Final (vote, constrained) |
|---|---|---|---|---|---|
| Artist | 308 | 0.189 | 0.252 | 0.471 | 0.552 |
| Airport | 268 | 0.248 | 0.345 | 0.702 | 0.739 |
| University | 260 | 0.414 | 0.561 | 0.583 | 0.652 |
| Astronaut | 240 | 0.534 | 0.622 | 0.695 | 0.750 |
| City | 238 | 0.000 | 0.001 | 0.139 | 0.205 |
| Company | 203 | 0.730 | 0.889 | 0.852 | 0.899 |
| MeanOfTransportation | 167 | 0.417 | 0.480 | 0.568 | 0.649 |
| Athlete | 148 | 0.350 | 0.509 | 0.525 | 0.600 |
| CelestialBody | 145 | 0.000 | 0.000 | 0.463 | 0.593 |
| Food | 135 | 0.635 | 0.842 | 0.742 | 0.801 |
| Building | 133 | 0.643 | 0.739 | 0.690 | 0.741 |
| Monument | 131 | 0.854 | 0.922 | 0.930 | 0.960 |
| WrittenWork | 122 | 0.080 | 0.105 | 0.105 | 0.150 |
| SportsTeam | 117 | 0.633 | 0.758 | 0.730 | 0.760 |
| ComicsCharacter | 89 | 0.744 | 0.829 | 0.734 | 0.785 |
| Politician | 85 | 0.615 | 0.811 | 0.748 | 0.777 |
| MusicalWork (unseen) | 838 | 0.001 | 0.004 | 0.014 | 0.022 |
| Film (unseen) | 779 | 0.001 | 0.001 | 0.060 | 0.090 |
| Scientist (unseen) | 744 | 0.009 | 0.021 | 0.229 | 0.283 |

*By how often the predicate occurs in train*

| Occurrences in train | gold | Baseline | Pre-LN | + copy + EntitySwap | Final (vote, constrained) |
|---|---|---|---|---|---|
| 0 | 2,763 | 0.000 | 0.000 | 0.000 | 0.000 |
| 1-9 | 474 | 0.000 | 0.000 | 0.067 | 0.087 |
| 10-99 | 2,214 | 0.245 | 0.332 | 0.377 | 0.481 |
| 100-999 | 6,695 | 0.273 | 0.362 | 0.411 | 0.544 |
| >=1000 | 4,294 | 0.250 | 0.325 | 0.496 | 0.598 |

*Triples that occur in train and triples that do not*

| Triple | gold | Baseline | Pre-LN | + copy + EntitySwap | Final (vote, constrained) |
|---|---|---|---|---|---|
| in train | 5,970 | 0.349 | 0.739 | 0.860 | 0.874 |
| not in train | 10,470 | 0.000 | 0.002 | 0.153 | 0.220 |

*The 15 most frequent gold predicates of test*

| Predicate | gold | Baseline | Pre-LN | + copy + EntitySwap | Final (vote, constrained) |
|---|---|---|---|---|---|
| birthPlace | 756 | 0.245 | 0.250 | 0.608 | 0.676 |
| location | 575 | 0.443 | 0.583 | 0.686 | 0.775 |
| birthDate | 554 | 0.254 | 0.245 | 0.269 | 0.352 |
| genre | 501 | 0.118 | 0.158 | 0.175 | 0.212 |
| country | 467 | 0.396 | 0.482 | 0.529 | 0.640 |
| runtime | 454 | 0.000 | 0.000 | 0.000 | 0.000 |
| producer | 444 | 0.000 | 0.000 | 0.000 | 0.000 |
| starring | 398 | 0.184 | 0.214 | 0.266 | 0.296 |
| director | 383 | 0.201 | 0.156 | 0.195 | 0.215 |
| nationality | 330 | 0.145 | 0.231 | 0.226 | 0.271 |
| deathPlace | 300 | 0.438 | 0.450 | 0.670 | 0.739 |
| followedBy | 276 | 0.000 | 0.000 | 0.002 | 0.000 |
| writer | 269 | 0.000 | 0.000 | 0.000 | 0.000 |
| precededBy | 253 | 0.038 | 0.042 | 0.031 | 0.040 |
| recordLabel | 240 | 0.000 | 0.000 | 0.064 | 0.078 |

