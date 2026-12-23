# school-no2-england

**How much nitrogen dioxide is there at each school in England, how sure can we be, and how much of it comes from the road outside?**

Nitrogen dioxide (NO2) comes mostly from traffic and heating. Defra's national map gives one background value per square kilometre,
so it cannot see the main road beside a playground. This tool adds the roads, tests the result against monitors in towns it has
never seen, and gives a range instead of a single confident number. It covers 24,665 schools and colleges for 2024.

- A **council air quality or public health officer** asks which schools to look at first, and where to put diffusion tubes.
- An **architect or school planner** asks how far back from the road a new building should go.
- A **developer or their consultant** asks what a site is likely to read before paying for monitoring.

[Open the demo map](https://air-and-flood-consultants.github.io/school-no2-england/) · [Method](docs/METHOD.md) ·
[Data and licences](DATA-LICENCES.md)

## What we found

All figures are micrograms per cubic metre (µg/m³), yearly average.

- **We estimate 46% of schools are above the World Health Organization guideline of 10.** In London it is nearly every school. We
  estimate none above the legal limit of 40.
- **We estimate 444 schools are above 20, and 285 of those are in London.** This is the least certain number here. Defra's background
  map reads too high in central London, and we trim it to match the monitors. Untrimmed, 1,015 London schools would be above 20.
- **Schools with more pupils on free meals have dirtier air.** We estimate an average of 12.2 for the fifth of state schools with the
  most pupils on free meals, and 8.8 for the fifth with the fewest. The gap is there outside London too: 11.2 against 8.2.
- **Defra's background map alone is not enough beside a road.** At Defra's own roadside monitors it reads 11 too low.

We left out each town in turn and asked every method to predict its monitors. This is the typical error:

| Method | Beside roads | Away from roads |
|---|---|---|
| Defra's background map | 11.1 | 2.1 |
| Defra's background and roadside maps together | 6.7 | 2.0 |
| Both Defra maps, adjusted to nearby monitors (kriging) | 4.7 | 3.9 |
| Random Forest | 4.6 | 2.2 |
| **This model** | **4.9** | **1.7** |

- **Machine learning did not win.** The Random Forest is slightly better beside busy roads and worse away from them, which is where
  most schools are. We use the simple model. It has 5 numbers you can read, and far from main roads it gives the background and no more.
- **The satellite did not clearly help.** Adding two years of Sentinel-5P images made this model a little worse at Defra's background
  monitors and a little better at council-run ones. Its pixels are several kilometres wide.

- **Traffic counts did not help either, in the forms we tried.** We added the Department for Transport's vehicles a day on each main road
  and ran the same test. The error beside roads was 4.90 with counts and 4.88 without, and the change is between 0.00 and +0.03 (95% range).
  Away from roads it was 1.73 against 1.73. So the model stays as it was. We show the count for each school's nearest main road as information only.

## Use it

Not a programmer? The [demo map](https://air-and-flood-consultants.github.io/school-no2-england/) needs nothing installed and has a
search box. The rest is for whoever looks after your data. You need [Python](https://www.python.org/downloads/) 3.10 or later and
[Git](https://git-scm.com/downloads). Type the commands into a terminal (Terminal on a Mac, PowerShell on Windows).

```bash
pip install git+https://github.com/air-and-flood-consultants/school-no2-england
```

**One school**, by name, postcode or its official number (URN):

```bash
school-no2 school "SE1 6HR"
```

**Which schools should this council look at first?**

```bash
school-no2 council Leeds --top 10
```

**What would it be at this spot, and how does it fall with distance from the road?** Give easting and northing, or latitude and
longitude:

```bash
school-no2 place 53.7997 -1.5492
```

Put `--json` before the command to get every number.

Each answer also gives the vehicles a day in 2024 on the nearest main road, both directions together. It says where that figure comes
from and how far away the count point is:

| Label | What it means | Schools |
|---|---|---|
| measured | counted in 2024 on what the road map shows as the same stretch | 3,937 |
| estimated | the Department for Transport's own 2024 estimate for what the road map shows as the same stretch. It advises using these with caution | 10,828 |
| borrowed | taken from elsewhere on the same road, so it may be well off | 1,854 |
| none | no 2024 figure on that road number within 10 km, mostly B roads. The Department may hold an older one, which we do not show | 5,908 |

The other 2,138 schools have no main road within 1 km. "The same stretch" means that no other A road or motorway joins between the
school's road and the count point. We work that out from the map, so it can be wrong. Where the nearest main road is a slip road, the figure
is for the through road, and the answer says so. A high count is a reason to look, not a sign that the estimate is too low.

### With an AI assistant

The same three questions are available to Claude, ChatGPT and other assistants that can use tools through the Model Context
Protocol (MCP), the common way to plug a program into an assistant:

```bash
pip install "school-no2-england[mcp] @ git+https://github.com/air-and-flood-consultants/school-no2-england"
```

Then add a local server that runs the command `school-no2-mcp`.

## What is new here

Pollution maps of schools exist, and so do land use regression and machine learning models of NO2. We did not find an open tool for
England that:

1. scores every school and says how much comes from the background and how much from main roads nearby;
2. publishes its test on towns it has not seen, beside Defra's own maps, with the methods that did not help;
3. gives the chance of being above each limit, checked against what really happened at monitors.

If you know of one, please open an issue and we will link to it.

## Limits

- **An estimate, not a measurement.** Only a diffusion tube or an analyser at the school can settle it.
- **It does not use traffic counts or know how narrow a street is.** Counts were tested in several forms and did not make it better. Traffic comes in only
  through Defra's roadside map, on the roads that map covers. At about 1 in 8 roadside monitors the real figure was at least
  40% higher than the model's, and at the worst it was double. Percy Street in Newcastle, narrow and full of buses, measured 41 and
  the model says 28. It is a B road with no 2023 or 2024 count on its road number within 10 km, so counts could not put it right. Streets that are not motorways, A roads or B roads are not seen at all.
- **How fast the figure falls away from a road is an assumption.** Nearly all roadside monitors stand within 20 metres of the road, so
  we could not test it further back. Do not set a building line on it.
- **B roads, motorways and the deep countryside are the least tested.** Only 8 monitors are within 50 metres of a B road and 5 within
  150 metres of a motorway, and none is beside a quiet country B road.
- **The range is honest for Defra's monitors and too narrow for council ones.** The 8 in 10 range held 80% to 94% of the time at
  Defra's monitors and 78% at council-run ones, which often stand in the worst street in town.
- **Inner London may still read 1 or 2 too high away from roads.** Only three background monitors there can tell us.
- **One point per school.** The register gives one position. A long site can have one clean end and one dirty end.
  Another 114 open schools have no position in the register and are left out.
- **2024 only.** NO2 is falling most years, so a school may be lower now.
- **London has fewer monitors here than exist.** The London network's owners do not allow commercial use, so we left its data out.
- This is a screening. It is not an air quality assessment for a planning application.

## Rebuild it

`data/` holds the small tables the tool needs. To rebuild them, download the files in [DATA-LICENCES.md](DATA-LICENCES.md), then:

```bash
pip install -e ".[build,mcp,test]"
```
```bash
python scripts/fetch_monitors.py --out <folder>/air/hub
```
```bash
python scripts/fetch_s5p.py --year 2024 --out <folder>/air/s5p/no2_2024.npz
```
```bash
python scripts/build_data.py --raw <folder>
```
```bash
python scripts/evaluate.py
```
```bash
python scripts/fetch_traffic.py --raw <folder>
```
```bash
python scripts/build_traffic.py --raw <folder>
```
```bash
python scripts/evaluate_traffic.py
```
```bash
pytest
```

Run the satellite step for 2023 as well. Give `<folder>` as a full path, outside the repo.

## Licence

Code: Apache 2.0. Data: Open Government Licence v3.0, see [DATA-LICENCES.md](DATA-LICENCES.md). Made by
[Air & Flood Consultants](https://www.airandfloodconsultants.co.uk).
