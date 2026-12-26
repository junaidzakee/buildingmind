# Occupancy-Aware Thermal Comfort Prediction for Energy-Efficient Smart Buildings

*First draft, 2026-12-26. Authors and affiliations: to be added. Results are from **validation** data unless marked as test. The test period was scored once, on 2026-12-26, after the rules for it had been published (research document, section 14). Every energy number is **simulated**; no real building saved energy. The source of each number is listed in the appendix.*

## Abstract

Heating and cooling often run for rooms that nobody uses. We ask how much a building can save if its control knows who is present now, and whether it helps to predict who will be present. We predict room occupancy from 15 minutes to one day ahead, predict thermal comfort (PMV) over the same horizons, and compare control strategies in a room simulator with measured occupancy and weather from two buildings: five university rooms in Singapore (ROBOD) and two zones in Switzerland, one office and one living/meeting zone (NEST SolAce). A random forest predicts presence better than assuming that nothing changes (Brier score on the test period 0.073 against 0.107 in SolAce, 0.050 against 0.059 in ROBOD). The comfort forecast was better on test in SolAce only, and the forecast of people counts was not better. LSTM and GRU networks, holidays and temperature did not improve it. In simulation on validation data, control by current occupancy used 22% less electricity than a constant setpoint in ROBOD and 53% less in SolAce, but people who arrived found rooms that were still recovering, so neither saving came at equal comfort. Against a timetable fitted to past use, the ROBOD saving was 12%. All of ROBOD's saving arose at night, when the rooms were empty. Adding the occupancy forecast did not save further energy. It reduced discomfort at arrivals: from 18 to 11 hours outside the comfort limit in ROBOD, for 0.6% more electricity. On the test period the SolAce saving was 48%, again with less comfort, the forecast again saved nothing, and its gain in comfort was much smaller. ROBOD had too few test days for a statistical test of energy. The evidence covers 23 validation dates in one building and one validation and one test year in the other, and the size of the ROBOD saving depends strongly on an assumed fan.

*Index terms:* occupancy prediction, thermal comfort, PMV, HVAC control, building simulation.

## I. Introduction

Buildings use about 40% of the world's energy, as reviewed in [1]. Much of the heating and cooling follows fixed schedules that assume full use of the rooms [7]. Rooms are often empty, so control that reacts to people looks attractive. Published expectations differ, however. One study reports savings of 13 to 20% from occupancy prediction in simulation [7]. A controlled field trial of occupancy-responsive thermostats in student residences measured 0 to 9% for cooling and 5 to 8% for heating in normal use, less than the models made beforehand had promised, and 20 to 30% for cooling only when the buildings were nearly empty [8].

Two questions are easily mixed up here. The first is what it is worth to know that a room is empty *now*. The second is what it is worth to know that it *will be* empty or used. Only the second needs a prediction model. We separate them:

> *How can occupancy information reduce HVAC energy use while people stay comfortable?*

Our contributions are:

1. A comparison of classical and deep models for room presence and people count on two public datasets, with rules fixed before the comparison and with the failures reported.
2. A comfort forecast with an analysis of how much the result depends on inputs that buildings do not measure.
3. A simulation study that separates the value of current occupancy from the value of a forecast, always with the comfort price beside the energy saving.

## II. Related work

**Occupancy prediction and control.** Dong et al. [7] combine three short-term occupancy predictors with a temperature rule and report 13% savings with on/off control and 20% with model predictive control, in simulation. Pritoni et al. [8] show the gap between such estimates and field measurements, and stress that when and where rooms are vacant matters more than average occupancy. Our results agree with the second point: the saving comes from long empty periods. [REFERENCE NEEDED: review of occupancy-based HVAC control] [REFERENCE NEEDED: study of the value of occupancy forecasts in predictive climate control]

**Thermal comfort.** PMV and PPD are the usual indices in the comfort standards. Cheung et al. [5] tested them on ASHRAE Global Thermal Comfort Database II [4] and found that PMV predicts the thermal sensation of 34% of people correctly, with a mean absolute error of about one unit. Clothing is rarely measured; Schiavon and Lee [6] model it from outdoor temperature, but this explains only 19 to 22% of its variance.

**Data.** ROBOD [2], [3] offers measured people counts with indoor climate and HVAC data for five university rooms. The NEST dataset [1] covers three units of a research building over four years; only SolAce has a presence sensor.

## III. Data

| | ROBOD | NEST SolAce |
| --- | --- | --- |
| Place and use | Singapore, five university rooms | Switzerland, one office and one living/meeting zone |
| Occupancy | measured count | measured presence |
| Training | 13 weekdays, September 2021 | July 2019 to June 2021 |
| Validation | 5 days (three rooms), 23 days (two rooms) | July 2021 to June 2022 |
| Test | December 2021 | July 2022 to June 2023 |
| Not measured | room size, air speed, clothing, activity | humidity, air speed, clothing, activity |

All series are brought to 15-minute steps in UTC. A zone counts as present if anyone was there during the step. Gap-filled occupancy is used neither as a target nor for scoring. Both datasets are published under CC BY 4.0. The comfort calculation was also checked on Database II [4], split by building.

## IV. Method

### A. Occupancy prediction

One model per building and horizon (15, 30, 60 and 1,440 minutes) predicts presence, and in ROBOD also the count. Inputs known at the time of issue are recent and past occupancy at the same time of day, and the calendar. Additional groups (CO2, Wi-Fi and power sensors, holidays, temperature) were tried separately. The algorithms are logistic and ridge regression, random forest [12], XGBoost [10], LSTM [REFERENCE NEEDED: LSTM] and GRU [11]. The baselines are persistence (nothing changes), the value of yesterday, and the usual profile of the training period.

The model with the lowest mean Brier score over the four horizons on validation was chosen. A count model is served only if its mean absolute error beats persistence.

### B. Comfort forecast

A second model predicts air temperature, and in ROBOD humidity, from their history and the state of the HVAC. PMV follows from ISO 7730 [REFERENCE NEEDED: ISO 7730:2005]. Missing inputs get stated defaults: radiant temperature equal to air temperature, 0.1 m/s air speed, 1.2 met, clothing from outdoor temperature [6], and 50% humidity in SolAce. |PMV| ≤ 0.5 counts as comfortable.

### C. Energy study

Each room is a small thermal network with five resistances, following the simple hourly method of ISO 13790 [REFERENCE NEEDED: ISO 13790:2008], plus a heat capacity for air and furniture, solved in 5-minute steps. The parameters of SolAce come mainly from a published study of the unit [9]. ROBOD's floor area (100 m² per room), envelope and equipment are assumed. Electricity is heat divided by a constant efficiency, plus fans or pumps that keep at least 30% flow while a room is conditioned. Moisture removal is left out.

The strategies differ only in when they hold the comfort setpoint:

| Strategy | Holds comfort |
| --- | --- |
| Always on | always |
| Trained timetable | on weekdays, from 30 minutes before the first to the last use seen in training |
| Current occupancy | when someone was there in the last 15 minutes |
| Forecast arrivals | also when presence is predicted within 30 minutes |
| Full forecast | also eases off before a predicted departure |
| Perfect arrivals | as forecast arrivals, with the true future |

Otherwise the room drifts between 16 and 30 °C. Forecasts come from models that never saw the days they predict.

### D. Hypotheses and statistics

The rules, metrics and tests of the energy study were written down before the first simulation; a rough prototype had been run before and is disclosed in the research document. "Equal comfort" means no more occupied hours outside the limit **and** no more person-hours of discomfort than the reference. A saving with worse comfort does not support a hypothesis. We resampled whole days in ROBOD and whole weeks in SolAce, and corrected the ten planned tests with Holm's method. The trained timetable, the day and night split and the milder setbacks were added later and are exploratory.

## V. Results

### A. Occupancy

| Mean over four horizons, validation | Model | Persistence | Difference (95% interval) |
| --- | --- | --- | --- |
| SolAce, presence, Brier score | 0.0488 | 0.0871 | −0.0383 (−0.0424 to −0.0342) |
| ROBOD, presence, Brier score | 0.0486 | 0.0666 | −0.0179 (−0.0239 to −0.0091) |
| ROBOD, count, error in people | 0.804 | 0.897 | −0.093 (−0.145 to −0.029) |

| Mean over four horizons, test | Model | Persistence | Difference (95% interval) |
| --- | --- | --- | --- |
| SolAce, presence, Brier score | 0.0733 | 0.1072 | −0.0340 (−0.0365 to −0.0315) |
| ROBOD, presence, Brier score | 0.0499 | 0.0594 | −0.0095 (−0.0147 to −0.0037) |
| ROBOD, count, error in people | 0.654 | 0.610 | +0.044 (−0.011 to +0.101) |

**On test, presence prediction kept its advantage in both buildings; count prediction did not.** SolAce's errors grew in the test year, when its zones were occupied in 18.9% of the steps instead of 11.3%. As a yes/no answer at a threshold of 0.5, its presence model had a lower F1 score than persistence at every horizon. ROBOD's test rests on 11 days.

The following points are from validation.

- **A random forest with occupancy history and calendar was best for presence in both buildings.** In a backtest with four starting points in SolAce, the GRU was slightly worse at all three horizons tested, significantly so at 15 minutes.
- **Holidays and temperature made the SolAce predictions slightly worse.**
- **Counts are hard to predict.** At 15 and 30 minutes, persistence was as good as or slightly better than the chosen model. The gain comes mostly from the one-day horizon.

### B. Comfort

| Mean PMV error, occupied steps, validation | Model | Persistence | Difference (95% interval) |
| --- | --- | --- | --- |
| SolAce | 0.0934 | 0.1097 | −0.0163 (−0.0220 to −0.0117) |
| ROBOD | 0.0547 | 0.0600 | −0.0053 (−0.0090 to −0.0004) |

| Mean PMV error, occupied steps, test | Model | Persistence | Difference (95% interval) |
| --- | --- | --- | --- |
| SolAce | 0.1157 | 0.1240 | −0.0083 (−0.0144 to −0.0021) |
| ROBOD | 0.0733 | 0.0734 | −0.0001 (−0.0040 to +0.0045) |

**On test the advantage remained in SolAce, at half the size, and disappeared in ROBOD.** Up to one hour ahead the model was better in both buildings. One day ahead it was worse than persistence in ROBOD (0.181 against 0.167) and not distinguishable from it in SolAce.

The following points are from validation, unless they name another source.

- **The gain is clear up to one hour, not at one day.** In ROBOD the model was slightly worse than persistence one day ahead.
- **The state of the HVAC helped a little in SolAce; predicted occupancy did not.** Even the true future occupancy gave no gain with the chosen algorithms.
- **Assumptions matter more than the model.** With the defaults, ROBOD is too warm in 76% of occupied steps. With 0.3 m/s air speed instead of 0.1 m/s it is 32%.
- **PMV describes individuals poorly.** On Database II, in buildings kept for validation, it gave the right comfort class for 33% of votes, in line with [5].

### C. Energy and comfort in simulation

| Against always on | ROBOD: electricity | hours outside, of 766 | SolAce: electricity | hours outside, of 1,592 |
| --- | --- | --- | --- | --- |
| Always on | 1,194 kWh | 0 | 2,328 kWh | 0.5 |
| Trained timetable | −10.9% | 0.2 | −17.2% | 57 |
| Current occupancy | −21.7% | 17.8 | −52.9% | 698 |
| Forecast arrivals | −21.2% | 11.0 | −51.7% | 645 |
| Full forecast | −21.1% | 11.0 | −53.2% | 655 |
| Perfect arrivals | −20.8% | 0 | −48.7% | 538 |

The table shows validation. The same strategies on the test period, each run once:

| Against always on, test | ROBOD: electricity | hours outside, of 329 | SolAce: electricity | hours outside, of 2,419 |
| --- | --- | --- | --- | --- |
| Always on | 879 kWh | 0.3 | 2,090 kWh | 1 |
| Trained timetable | −13.2% | 0.3 | −16.3% | 140 |
| Current occupancy | −31.4% | 17.5 | −47.5% | 782 |
| Forecast arrivals | −31.1% | 14.5 | −47.2% | 772 |
| Full forecast | −31.1% | 14.5 | −49.2% | 817 |
| Perfect arrivals | −30.7% | 1.0 | −42.6% | 614 |

**ROBOD had only nine complete test days, fewer than the ten we had fixed as the minimum, so its test column shows totals without a statistical test.** In SolAce (260 days in 47 weeks) the planned tests gave the same main answers as validation. Current occupancy saved 47.5% (43.3 to 51.7) against always on, with less comfort. The full forecast saved nothing against current occupancy: +0.1% (−0.8 to 1.0). Easing off before departures saved 3.8% (2.8 to 4.9), now with clearly less comfort. Against the trained timetable, current occupancy saved 37.3% (32.8 to 41.7), with less comfort. **The comfort gained by forecast arrivals was much smaller than on validation:** 10 of 782 hours in SolAce and 3 of 17.5 hours in ROBOD.

The numbers in the rest of this section are from validation.

**Knowing who is present saves simulated energy, mostly while rooms are empty.** The saving of current occupancy against always on is 21.7% (18.2 to 25.3) in ROBOD and 52.9% (48.4 to 57.5) in SolAce. The hypothesis was a saving *at equal comfort*, and it **failed** in both buildings. Against the trained timetable the saving is 12.1% (8.9 to 15.9) in ROBOD and 43.1% (38.5 to 47.9) in SolAce, again with less comfort. In ROBOD, control by occupancy saved 75% at night and 0.1% between 07:00 and 22:00, so all of its saving arose at night. In SolAce, about half arose by day.

**Forecasting buys comfort at arrivals rather than energy.** The hypothesis that a forecast saves energy against current occupancy **failed**. In ROBOD the full forecast used 0.6% more electricity and avoided 6.8 of 17.8 hours outside the limit. In SolAce no saving was shown: −2.2% in the planned test, and +0.7% (−0.3 to 1.8) with equal settings. At equal settings, even a perfect arrival forecast used more electricity than current occupancy, in every room type we tried, because it conditions the room earlier. What it buys is a comfortable room: in ROBOD, no hours outside the limit for 1.1% more electricity.

**Two further hypotheses failed.** Slow equipment did not profit more from a 30-minute forecast than fast equipment; in SolAce it profited less, because half an hour is too short a notice. Easing off before a predicted departure saved nothing in ROBOD and 3.1% in SolAce, there at slightly lower comfort.

**A milder setback is a cheap way to better comfort in ROBOD.** Drifting only between 20 and 27 °C, current occupancy still saved 16.1% and no occupied hour was outside the limit. In SolAce the saving fell to 37.5%, with 424 hours still outside. This is exploratory.

### D. Is the simulator to be trusted?

The energy balance closes, and a steady state agrees with a hand calculation. Simulated heating and cooling of SolAce are of the size that its meters show. ROBOD's cooling meter agrees with the simulation only in order of magnitude. A second, simpler model written separately gives the same order of the strategies in electricity in the main room types. **It does not confirm the size of the ROBOD saving: 4% instead of 22%.** The main reason is the fan. In the first model it runs at 30% flow all night when the room is conditioned; in the second it stops with the cooling.

## VI. Discussion

For a building operator the order of steps is clear. First stop conditioning rooms that stay empty for hours, above all at night. A good timetable does a part of this, and a presence sensor does more. Next limit how far the rooms drift. A forecast comes last, where people must find a comfortable room on arrival and the days are regular. In SolAce the forecast rarely announced arrivals after a long absence, which are those that matter most.

This does not make prediction useless. The comfort it buys costs little energy in ROBOD, though on test it bought less of it. It does mean that a saving reported for "predictive" control should be compared with control by current occupancy, not only with a constant setpoint; otherwise the forecast gets credit that belongs to a presence sensor.

The difference between 22 and 12% in ROBOD shows how much the reference matters. The field trial in [8] warns in the same direction: measured savings were smaller than modelled ones, and largest when the building was nearly empty.

## VII. Limits

- **Simulation only.** No strategy ran in a real building.
- **ROBOD is small:** 23 dates for the energy study, five of them with all rooms. Its fan, floor area and envelope are assumed. Without the assumed fan flow its saving falls to about 6%.
- **No moisture removal,** which is a large part of cooling in Singapore.
- **The second model finds 4% instead of 22%** in ROBOD.
- **Comfort is scored with air temperature as radiant temperature.** With the simulator's own operative temperature, ROBOD would have 78.5 hours too warm even when always on, and 241.5 under current occupancy.
- **SolAce's emitters are known only in kind.** The dataset paper lists ceiling heating and cooling [1], not how fast it responds. We assumed a delay of 2 hours. With fast equipment the saving is about 62%.
- **Air speed, clothing and activity are assumed,** and PMV fits individuals poorly.
- **The occupancy algorithm was chosen on the same validation year** in which the energy study ran. The one run on the test period addresses this: SolAce's saving was 47.5% there instead of 52.9%. ROBOD's nine test days are too few to say. The test periods had been scored for earlier models, so they were not unseen.
- **One building per climate, constant efficiency, no predictive optimisation.** The perfect forecast is an upper bound for our rules, not for every controller.

## VIII. Conclusion

Occupancy information lowered simulated HVAC electricity in both buildings, mostly by letting empty rooms drift, and at a price in comfort for those who arrive. A sensor for current presence gives that saving. Our presence forecasts, although better than persistence on test in both buildings, did not add to it. On validation they made arrivals more comfortable for little energy in one building and helped less in the other; on test this gain was small in both. Next steps are a field trial, a longer dataset with people counts, and an earlier start for slow equipment based on the one-day forecast.

## References

Opened for this draft on 2026-12-26. Where only the abstract could be opened, this is said; read the full text before submission.

[1] P. Heer, C. Derungs, B. Huber, F. Bünning, R. Fricker, S. Stoller, and B. Niesen, "Comprehensive energy demand and usage data for building automation," *Scientific Data*, vol. 11, 469, 2024, doi: 10.1038/s41597-024-03292-2.
[2] Z. D. Tekler *et al.*, "ROBOD, room-level occupancy and building operation dataset," *Building Simulation*, vol. 15, no. 12, pp. 2127–2137, 2022, doi: 10.1007/s12273-022-0925-9. *(Abstract only.)*
[3] Z. D. Tekler, E. Ono, Y. Peng, S. Zhang, B. Lasternas, and A. Chong, "ROBOD, Room-level Occupancy and Building Operation Dataset," figshare, version 7, 2022, doi: 10.6084/m9.figshare.19234530.v7. *(Author names as on the dataset page. The article [2] spells the fourth author S. Zhan.)*
[4] V. Földváry Ličina *et al.*, "Development of the ASHRAE Global Thermal Comfort Database II," 2018, doi: 10.1016/j.buildenv.2018.06.022. *(Abstract only.)*
[5] T. Cheung, S. Schiavon, T. Parkinson, P. Li, and G. Brager, "Analysis of the accuracy on PMV – PPD model using the ASHRAE Global Thermal Comfort Database II," *Building and Environment*, 2019, doi: 10.1016/j.buildenv.2019.01.055.
[6] S. Schiavon and K. H. Lee, "Dynamic predictive clothing insulation models based on outdoor air and indoor operative temperatures," *Building and Environment*, 2012, doi: 10.1016/j.buildenv.2012.08.024.
[7] J. Dong, C. Winstead, J. Nutaro, and T. Kuruganti, "Occupancy-based HVAC control with short-term occupancy prediction algorithms for energy-efficient buildings," *Energies*, vol. 11, 2427, 2018, doi: 10.3390/en11092427.
[8] M. Pritoni, J. M. Woolley, and M. P. Modera, "Do occupancy-responsive learning thermostats save energy? A field study in university residence halls," *Energy and Buildings*, 2016, doi: 10.1016/j.enbuild.2016.05.024.
[9] P. Florio *et al.*, "Performance assessment of a nZEB carbon neutral living/office space and its integration into a district energy-hub," *Energies*, vol. 15, no. 3, 793, 2022, doi: 10.3390/en15030793.
[10] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," 2016, arXiv:1603.02754.
[11] K. Cho *et al.*, "Learning phrase representations using RNN encoder–decoder for statistical machine translation," 2014, arXiv:1406.1078.
[12] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

Still needed: a review of occupancy-based HVAC control; a study of the value of occupancy forecasts in predictive control; LSTM; the texts of ISO 7730:2005 and ISO 13790:2008.

## Appendix: source of every number

"Research document" is `docs/research/S2_OCCUPANCY_COMFORT.md`. Runs are folders or files under `data/derived/occupancy-comfort/` (not in the repository; the research document gives the commands that recreate them). Models are rows of `ml.model`.

| Numbers | Section | Run or model |
| --- | --- | --- |
| Presence Brier scores, count errors, intervals (V-A table) | 9; rehearsal in 14 | `final-run/models-validation-20261226102505`; models `701dc31e…` (SolAce), `050545f5…` (ROBOD) |
| All test results of the models (V-A, V-B) | 14, results | `final-run/models-test` |
| All test results of the energy study (V-C) | 14, results | `final-run/energy-test` |
| GRU, holidays and temperature against the random forest | 9, SolAce backtest | `backtests/b-solace-20261225164129` |
| Counts at 15 and 30 minutes | 9, ROBOD counts | model `050545f5…` |
| Comfort forecast errors and intervals (V-B table) | 11; rehearsal in 14 | `final-run/models-validation-20261226102505`; models `bbaea95e…` (SolAce), `33af2550…` (ROBOD) |
| Horizons, HVAC state, predicted and true future occupancy | 11, SolAce backtest and grids | `comfort-forecast/b-solace-backtest-20261225194222`, `b-solace-grid-20261225193031`, `b-robod-grid-20261225191504` |
| 76% and 32% too warm in ROBOD | 10 | recorded in the section only, no stored run |
| 33% of votes in the right class | 5 (accuracy 0.334) | recorded in the section only |
| Electricity and hours by strategy, 21.7%, 52.9%, −0.6%, −2.2%, 3.1%, 1.1%, 6.8 h | 12 | `energy-study/20261226054501` |
| Trained timetable; 12.1%, 43.1%; night 75%, day 0.1%; SolAce about half by day | 13 | `energy-study-additions/20261226100545` |
| Setback 20 to 27 °C: 16.1%, 37.5%, 424 h | 13 | `energy-study-additions/20261226100545` |
| +0.7% with equal settings in SolAce | 13, H5 on SolAce | `energy-study-additions/20261226100545` |
| 4% in the second model; about 6% without fan flow; 62% with fast equipment; 78.5 and 241.5 h | 12, independent check and assumptions | `energy-study/20261226054501` |
| Days, dates and splits | 2, 8 | `contracts/dataset-mappings/robod.yaml`, `nest-solace.yaml` |
| 40%, 13 to 20%, 0 to 9%, 5 to 8%, 20 to 30%, 34%, 19 to 22% | not ours | references [1], [7], [8], [8], [8], [5], [6] |
