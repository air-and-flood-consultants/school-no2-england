# Method

Every figure is a yearly average in micrograms per cubic metre (µg/m³) for 2024 unless it says otherwise.

## 1. The estimate

    NO2 = background - shave x (background above 15) + road part

**Background** is Defra's modelled background map, one value per square kilometre. The part above 15 is trimmed by 88%,
because in 2024 the map reads 5 to 8 too high in the middle of London. That share is set by background monitors alone. At a roadside
monitor a high background and a busy road cannot be told apart.

**Road part** adds up 4 measures, each with a weight of zero or more:

- The length of main road around the point, where a metre of road at distance d counts `exp(-d / s) / s`. There is one measure for each
  s of 15, 40 and 100 metres. Main roads are the motorways, A roads and B roads in OS Open Roads. Where the background is under 8,
  ordinary A and B roads are scaled down by background / 8, because we assume they are quieter in clean places. Motorways and dual
  carriageways are not scaled.
- For the nearest road in Defra's roadside map, that road's modelled value above the background, fading as `exp(-d / 40)`. This is the
  only place where traffic volume comes in.

We first gave motorways, dual A roads, single A roads and B roads their own weights. Too few monitors stand beside motorways and B roads to
learn them: a motorway came out weaker than a side street. One shared curve is about as good
overall, a little worse at council-run monitors, and far better beside both. The scaling below a background of 8 was
added because a B road in a dale was coming out like one in a city. It is an assumption: we did not compare other thresholds. It touches few
monitors (24 of 449) but 43% of schools, and lowers 782 of those by more than 1. At the roadside monitors it changes, the error goes from 5.2
to 5.0.

Every measure fades to nothing. Far from a main road the answer is the background and no more. That is deliberate. Most monitors stand
at the kerb of a busy road and most schools do not, so a free-form model learns the kerb.

The 5 numbers (4 weights and the shave) are fitted by least squares, roads and shave in turn, with none below zero. Background and roadside monitors get equal
say, although there are nearly five times as many roadside ones.

## 2. Monitors

| Network | 2024 monitors in England | Used for |
|---|---|---|
| Defra's national analysers and its Urban NO2 Network of diffusion tubes | 372 | fitting and testing |
| Council-run analysers shown on UK-AIR, without the London network, with 75% of the year or more | 77 | testing, and the size of the range. Not published here |

The same monitors in 2023 are used too, each with that year's maps.

## 3. Tests

**Unseen towns.** Monitors less than 12 km apart belong to one town, which gives 71. Greater London is one of them. Each town is left out,
the method is fitted to the rest, and the town is predicted. Typical error (mean absolute error) and, in brackets, the average of
estimate minus measurement:

| Method | Defra roadside (307) | Defra background (65) | Council, all (77) |
|---|---|---|---|
| Defra's background map | 11.1 (-11.1) | 2.1 (-0.5) | 9.5 (-8.1) |
| Defra's background and roadside maps | 6.7 (-5.8) | 2.0 (-0.3) | 7.0 (-5.2) |
| Both maps, with kriging of what they miss | 4.7 (-1.2) | 3.9 (+3.9) | 5.6 (-1.7) |
| Random Forest | 4.6 (-0.2) | 2.2 (+1.1) | 5.5 (-0.4) |
| Random Forest with the satellite | 4.7 (-0.2) | 2.3 (+1.2) | 5.5 (-0.2) |
| This model | 4.9 (-0.8) | 1.7 (-0.1) | 5.6 (-1.9) |
| This model with the satellite | 4.9 (-0.8) | 2.0 (+1.2) | 5.2 (-1.0) |

Defra's maps are calibrated with its own analysers, so they have already seen part of this test. That favours the first two rows.

Small groups, both networks: 8 monitors within 50 m of a B road, error 5.6 (-1.4); 5 within 150 m of a motorway, error 2.0 (-0.5); 12 where
the background is under 6, error 1.6 (-0.1). Nearly all roadside monitors (93% of those near a main road) stand within 20 m of it, so the
curve further back rests on its fixed shape and not on a test.

**Unseen spots.** Monitors less than 500 m apart are one spot, and spots are left out in ten groups. This is a school in a town that has
monitors, just not beside it:

| Method | Defra roadside | Defra background | London background, both networks (20) | Inner London background (3) |
|---|---|---|---|---|
| Defra's background map | 11.1 | 2.1 | 5.0 (+2.5) | 7.0 (+7.0) |
| Random Forest | 4.5 | 2.2 | 4.2 (+3.8) | 8.5 (+8.5) |
| This model | 5.0 | 1.8 | 2.7 (-0.9) | 1.6 (+1.6) |

**Choices made while looking at these tests.** We picked the starting point of the trim (15), the use of background monitors alone to set it,
the shared road curve and the scaling in clean places after seeing results like these, so our own rows are slightly flattered. The choice of 15 changes little:

| Trim starts at | Defra roadside | Defra background | Council, all | Schools above 10 |
|---|---|---|---|---|
| 10 | 5.0 | 1.8 | 5.2 | 47% |
| 12 | 5.0 | 1.8 | 5.4 | 47% |
| **15** | **4.9** | **1.7** | **5.6** | **46%** |
| 18 | 4.7 | 1.9 | 5.3 | 45% |

**How much the trim matters.** Schools whose estimate is above 20:

| Trim of the background above 15 | London | Rest of England |
|---|---|---|
| None: Defra's map as it is | 1,015 | 113 |
| 88%, this model | 285 | 159 |
| 100% | 236 | 176 |

## 4. How sure

The range comes from real errors at monitors left out in the unseen-spot test. A place with a road part under 1 gets the errors of
background monitors, one over 3 gets the errors of roadside monitors, and in between they are blended. The likely range is the middle 80%
of those errors, and the chance of being above a limit is the share of errors that would take the estimate past it.

| Monitors | Measured value inside the likely range |
|---|---|
| Defra roadside | 80% |
| Defra background | 94% |
| Council, all | 78% |

When we said the chance of being above 20 was about 5%, it happened at 12% of those monitors, so a low chance beside a busy street is not
an all clear. When we said about 88%, it happened at 91%.

Beside roads, real readings are more often far above the estimate than far below it. So 167 schools have an estimate of 20 or less and still
a chance of more than half of being above 20.

## 5. Schools

All open schools and colleges in England in the register of 22 December 2026, without universities, online providers, centres that are not
schools, and 114 that have no position in the register. A school counts as above a limit when its estimate is. The free meals comparison uses state schools other than special schools, split into five equal groups.

## 6. The satellite

Sentinel-5P measures NO2 in the whole column of air, once a day at about 1 pm, in pixels a few kilometres wide. We averaged every clear
overpass of 2023 and 2024 (about 200 a year at a typical place, quality value above 0.75). It gave no clear gain: see the tables above.

## 7. Traffic counts: tested, not used

**The question.** A quiet A road counts like a packed one in our road measures. Does the number of vehicles put that right?

**The counts.** The Department for Transport publishes average vehicles a day at count points. We use all motor vehicles, both directions, 2023
figures for 2023 monitors and 2024 figures for 2024 monitors. Only points with a 2024 figure are used, and a year without a figure stays blank.
Older figures exist for many B roads and are left out. In the test only, a line without a figure takes the middle value for its kind of road.
One side of a dual carriageway, or a slip road, takes half.

**Which count belongs to which road.** A count holds for a stretch of road, normally from one junction with another main road to the next. So we cut
the roads in OS Open Roads wherever a motorway or an A road of another number joins, at a roundabout and through slip roads too. The two sides of a
dual carriageway are put back together where they run side by side. Each road line then takes the nearest count point on its own piece of road,
if that is no further away than the stretch is long (500 m for B roads, where no length is given). Otherwise it borrows the nearest point with
the same road number within 10 km. Slip roads always borrow, because their own traffic is not counted.

**How good that match is.** The Department names the roads at both ends of most stretches, and we did not use those names to match. For 11,737 schools
beside an A road or motorway with a count on its own stretch, every A road and motorway named there meets the same piece of road on our map 92% of the time.
With the nearest point by distance alone it is 88%. In the misses we read, some names were out of date or mistyped and some matches may be wrong. That is
why the tool says "what the road map shows as the same stretch".

**The rule, fixed before the test.** Counts go into the model only if the 95% range of the change in error at Defra's roadside monitors is all below
zero, and the error at its background monitors does not rise by 0.05 or more. The range comes from drawing the 71 towns again 10,000 times.

We first ran the test with counts matched by distance alone, and it failed the rule. A review then found wrong matches near junctions. We changed the match
as described above and ran the test again under the same rule. It failed again. The table shows the second run.

**The result.** Typical error in unseen towns, 2024:

| Method | Defra roadside (307) | Change (95% range) | Defra background (65) | Change (95% range) |
|---|---|---|---|---|
| This model | 4.88 | | 1.73 | |
| With traffic added | 4.90 | +0.02 (0.00 to +0.03) | 1.73 | -0.01 (-0.02 to 0.00) |
| Traffic instead of road length | 6.07 | +1.19 (+0.36 to +1.62) | 1.75 | +0.02 (-0.33 to +0.29) |
| Square root of traffic instead of road length | 5.26 | +0.38 (-0.02 to +0.60) | 1.75 | +0.01 (-0.19 to +0.20) |
| Best of these four, chosen inside the training towns | 4.88 | 0.00 (0.00 to 0.00) | 1.73 | 0.00 (0.00 to 0.00) |

"With traffic added" was the main candidate. It keeps the present measures and adds the same three with each metre multiplied by vehicles a day.
It fails the rule, so the model, the school estimates and their ranges are unchanged. Fitted to every town, the three added measures get no weight at all.

- **Other settings give the same answer.** We tried whole counts on each carriageway, no scaling in clean places, no borrowed counts, counts matched by distance
  alone, and towns 6 km or 20 km apart. The change beside roads was between 0.00 and +0.04 each time.
- **Council-run monitors agree.** All 77: 5.60 without and 5.62 with (change 0.00 to +0.09). The square root version did better there, 5.38, but its range
  runs from -0.82 to +0.56.
- **A Random Forest shows no clear gain.** Beside roads it goes from 4.61 to 4.68 (change -0.10 to +0.24), and at council-run monitors from 5.55 to 5.33
  (change -0.62 to +0.04). This is the average of two smaller forests, so it differs a little from the table in section 3.
- **What the model misses is hardly linked to traffic.** The rank correlation between its error at roadside monitors and the vehicles on the nearest main road
  is -0.06. One likely reason is that Defra's roadside map, which the model already uses, has traffic in it. We did not test that.
- **Better counts would not obviously help.** At the 68 roadside monitors beside a road counted in 2024, the error is 4.38 without and 4.36 with.
- **Percy Street, Newcastle** measured 41 and stays at 28. It has no 2023 or 2024 count on its road number within 10 km.
- **This holds for the forms tried.** Another way of using the counts could still help.

We did not go on to lorries and buses, because total vehicles gave nothing to build on. The full figures are in `results/traffic.json`,
and the check of the match is in `results/traffic_match.json`.
