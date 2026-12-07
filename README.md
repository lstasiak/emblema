# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/lstasiak/emblema/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                                                                      |    Stmts |     Miss |   Branch |   BrPart |   Cover |   Missing |
|------------------------------------------------------------------------------------------ | -------: | -------: | -------: | -------: | ------: | --------: |
| src/emblema/catalog/adapters/archive/block\_corpus\_archive.py                            |       71 |        0 |        6 |        0 |    100% |           |
| src/emblema/catalog/adapters/in\_memory/corpus\_reader.py                                 |       29 |        0 |        6 |        0 |    100% |           |
| src/emblema/catalog/adapters/in\_memory/corpus\_repository.py                             |       18 |        0 |        4 |        0 |    100% |           |
| src/emblema/catalog/adapters/persistence/corpus\_record.py                                |       21 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/adapters/persistence/corpus\_repository.py                            |       33 |        1 |        4 |        1 |     95% |        46 |
| src/emblema/catalog/adapters/persistence/corpus\_version\_record.py                       |       45 |        0 |        2 |        0 |    100% |           |
| src/emblema/catalog/adapters/persistence/orm.py                                           |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/cmapss.py                                            |      129 |        0 |       44 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/eicu\_demo.py                                        |      211 |        0 |       70 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/esa\_ad.py                                           |      164 |        0 |       42 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/esa\_ad\_raw.py                                      |      191 |        8 |       56 |        4 |     95% |238, 245-250, 257, 261, 269 |
| src/emblema/catalog/adapters/readers/excluded\_months.py                                  |       26 |        0 |        6 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/file\_chunks.py                                      |        7 |        0 |        2 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/greenbyte.py                                         |      237 |        0 |       74 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/opssat\_ad.py                                        |      111 |        0 |       36 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/physionet2012.py                                     |      125 |        0 |       44 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/physionet2019.py                                     |      116 |        0 |       40 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/skab.py                                              |      116 |        0 |       38 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/smd.py                                               |       81 |        0 |       28 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/subsets.py                                           |        9 |        0 |        4 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/tep.py                                               |      125 |        0 |       36 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/text.py                                              |       21 |        0 |        8 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/unit\_files.py                                       |       48 |        1 |       20 |        0 |     99% |        55 |
| src/emblema/catalog/adapters/readers/utsd.py                                              |      198 |        0 |       64 |        0 |    100% |           |
| src/emblema/catalog/adapters/readers/wqp.py                                               |      197 |        0 |       52 |        0 |    100% |           |
| src/emblema/catalog/adapters/synthetic/synthetic\_corpus\_reader.py                       |       91 |        0 |       12 |        0 |    100% |           |
| src/emblema/catalog/adapters/tokenisation/published\_window\_tokeniser.py                 |       34 |        0 |        2 |        0 |    100% |           |
| src/emblema/catalog/adapters/tokenisation/sliding\_window.py                              |      135 |        0 |       38 |        0 |    100% |           |
| src/emblema/catalog/application/assemblers/corpus\_version\_ref\_assembler.py             |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/application/assemblers/published\_corpus\_manifest\_assembler.py      |       47 |        0 |        6 |        0 |    100% |           |
| src/emblema/catalog/application/use\_cases/publish\_corpus.py                             |       47 |        0 |        4 |        0 |    100% |           |
| src/emblema/catalog/application/use\_cases/register\_corpus.py                            |       16 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/application/use\_cases/register\_corpus\_version.py                   |       33 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/application/use\_cases/tokenise\_corpus\_version.py                   |      112 |        0 |       36 |        0 |    100% |           |
| src/emblema/catalog/contracts/corpus\_version\_ref.py                                     |       24 |        0 |        8 |        0 |    100% |           |
| src/emblema/catalog/contracts/events.py                                                   |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/contracts/exceptions.py                                               |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/contracts/identifiers.py                                              |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/contracts/observed\_value.py                                          |       12 |        0 |        6 |        0 |    100% |           |
| src/emblema/catalog/contracts/observed\_window.py                                         |       29 |        0 |       12 |        0 |    100% |           |
| src/emblema/catalog/contracts/published\_channel.py                                       |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/contracts/published\_channel\_statistics.py                           |       15 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/contracts/published\_corpus\_manifest.py                              |       42 |        0 |       18 |        0 |    100% |           |
| src/emblema/catalog/contracts/published\_corpus\_manifest\_json.py                        |      197 |        0 |       64 |        0 |    100% |           |
| src/emblema/catalog/contracts/published\_value\_bounds.py                                 |        3 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/contracts/static\_value.py                                            |       10 |        0 |        4 |        0 |    100% |           |
| src/emblema/catalog/contracts/window\_tokeniser.py                                        |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/domain/channels/channel\_schema.py                                    |       27 |        0 |        6 |        0 |    100% |           |
| src/emblema/catalog/domain/channels/channel\_statistics.py                                |      100 |        1 |       52 |        3 |     97% |102, 133-\>exit, 151-\>exit |
| src/emblema/catalog/domain/channels/channel\_vocabulary.py                                |       48 |        0 |       24 |        0 |    100% |           |
| src/emblema/catalog/domain/channels/normalisation.py                                      |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/domain/cleaning/cleaning\_policy.py                                   |       23 |        0 |        6 |        0 |    100% |           |
| src/emblema/catalog/domain/cleaning/cleaning\_record.py                                   |       15 |        0 |        4 |        0 |    100% |           |
| src/emblema/catalog/domain/cleaning/value\_bounds.py                                      |       18 |        0 |        8 |        0 |    100% |           |
| src/emblema/catalog/domain/exceptions.py                                                  |       92 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/domain/identifiers.py                                                 |       31 |        0 |        8 |        0 |    100% |           |
| src/emblema/catalog/domain/measurements/corpus\_unit.py                                   |       14 |        0 |        2 |        0 |    100% |           |
| src/emblema/catalog/domain/measurements/observation.py                                    |       12 |        0 |        6 |        0 |    100% |           |
| src/emblema/catalog/domain/measurements/static\_feature.py                                |       10 |        0 |        4 |        0 |    100% |           |
| src/emblema/catalog/domain/measurements/time\_extent.py                                   |       15 |        0 |        4 |        0 |    100% |           |
| src/emblema/catalog/domain/registry/corpus.py                                             |       54 |        0 |       20 |        0 |    100% |           |
| src/emblema/catalog/domain/registry/corpus\_content.py                                    |       10 |        0 |        4 |        0 |    100% |           |
| src/emblema/catalog/domain/registry/corpus\_description.py                                |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/domain/registry/corpus\_source.py                                     |        9 |        0 |        4 |        0 |    100% |           |
| src/emblema/catalog/domain/registry/corpus\_version.py                                    |       51 |        0 |       14 |        0 |    100% |           |
| src/emblema/catalog/domain/registry/licence.py                                            |       10 |        0 |        4 |        0 |    100% |           |
| src/emblema/catalog/domain/tokenisation/archived\_corpus.py                               |       15 |        0 |        8 |        0 |    100% |           |
| src/emblema/catalog/domain/tokenisation/placed\_window.py                                 |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/domain/tokenisation/split\_policy.py                                  |       36 |        0 |        4 |        0 |    100% |           |
| src/emblema/catalog/domain/tokenisation/tokenisation\_manifest.py                         |       39 |        0 |        8 |        0 |    100% |           |
| src/emblema/catalog/domain/tokenisation/tokenisation\_scheme.py                           |       57 |        0 |       16 |        0 |    100% |           |
| src/emblema/catalog/domain/tokenisation/unit\_split.py                                    |       38 |        0 |       16 |        0 |    100% |           |
| src/emblema/catalog/domain/tokenisation/window\_reconstruction.py                         |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/domain/tokenisation/window\_spec.py                                   |       30 |        0 |       10 |        0 |    100% |           |
| src/emblema/catalog/ports/corpus\_archive.py                                              |       13 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/ports/corpus\_reader.py                                               |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/ports/corpus\_repository.py                                           |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/catalog/ports/tokeniser.py                                                    |       13 |        0 |        0 |        0 |    100% |           |
| src/emblema/config/api\_settings.py                                                       |       29 |        0 |        0 |        0 |    100% |           |
| src/emblema/config/artifact\_store\_settings.py                                           |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/config/boosting\_settings.py                                                  |        2 |        0 |        0 |        0 |    100% |           |
| src/emblema/config/broker\_settings.py                                                    |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/config/compute\_tiers.py                                                      |       34 |        0 |        2 |        0 |    100% |           |
| src/emblema/config/convolution\_settings.py                                               |        3 |        0 |        0 |        0 |    100% |           |
| src/emblema/config/database\_settings.py                                                  |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/config/identity\_settings.py                                                  |       40 |        0 |       14 |        0 |    100% |           |
| src/emblema/config/lora\_settings.py                                                      |        3 |        0 |        0 |        0 |    100% |           |
| src/emblema/config/named\_issuer.py                                                       |        3 |        0 |        0 |        0 |    100% |           |
| src/emblema/config/patch\_settings.py                                                     |        2 |        0 |        0 |        0 |    100% |           |
| src/emblema/config/probe\_settings.py                                                     |        3 |        0 |        0 |        0 |    100% |           |
| src/emblema/config/schedule\_settings.py                                                  |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/config/settings.py                                                            |       48 |        0 |       12 |        0 |    100% |           |
| src/emblema/config/telemetry\_settings.py                                                 |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/config/worker\_settings.py                                                    |       53 |        0 |       16 |        0 |    100% |           |
| src/emblema/entrypoints/api/adapters.py                                                   |       15 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/api/api\_server.py                                                |       14 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/api/composition\_root.py                                          |      115 |        0 |       10 |        1 |     99% | 297-\>304 |
| src/emblema/entrypoints/api/emblema\_api.py                                               |       50 |        0 |        6 |        0 |    100% |           |
| src/emblema/entrypoints/api/health\_routes.py                                             |       28 |        0 |        2 |        0 |    100% |           |
| src/emblema/entrypoints/api/problem\_details.py                                           |       53 |        0 |       10 |        1 |     98% | 108-\>113 |
| src/emblema/entrypoints/api/readiness.py                                                  |       18 |        0 |        2 |        0 |    100% |           |
| src/emblema/entrypoints/api/readiness\_report.py                                          |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/api/request\_size\_limit.py                                       |       32 |        1 |       10 |        2 |     93% |27, 38-\>51 |
| src/emblema/entrypoints/api/schemas/health\_resource.py                                   |        2 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/api/schemas/readiness\_resource.py                                |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/api/services.py                                                   |       15 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/api/telemetry/counted\_answers.py                                 |       17 |        0 |        2 |        1 |     95% |   25-\>27 |
| src/emblema/entrypoints/api/telemetry/instrumented\_inference\_runtime.py                 |       36 |        9 |        0 |        0 |     75% |     45-56 |
| src/emblema/entrypoints/api/telemetry/instrumented\_window\_tokeniser.py                  |       17 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/api/telemetry/telemetry.py                                        |       53 |        3 |        2 |        1 |     93% |     43-47 |
| src/emblema/entrypoints/cli/campaign/adapters.py                                          |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/campaign/campaign\_cli.py                                     |      128 |        1 |       20 |        1 |     99% |       251 |
| src/emblema/entrypoints/cli/campaign/campaign\_invocation.py                              |       13 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/campaign/composition\_root.py                                 |       46 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/campaign/known\_tasks.py                                      |      103 |       13 |       20 |        1 |     80% |90, 189-202, 351 |
| src/emblema/entrypoints/cli/campaign/services.py                                          |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/campaign\_run/adapters.py                                     |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/campaign\_run/campaign\_run\_cli.py                           |       36 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/campaign\_run/campaign\_run\_invocation.py                    |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/campaign\_run/composition\_root.py                            |       33 |        0 |        2 |        0 |    100% |           |
| src/emblema/entrypoints/cli/campaign\_run/services.py                                     |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/pretrain/adapters.py                                          |       11 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/pretrain/composition\_root.py                                 |       55 |        0 |        4 |        0 |    100% |           |
| src/emblema/entrypoints/cli/pretrain/pretrain\_cli.py                                     |       91 |        0 |       18 |        0 |    100% |           |
| src/emblema/entrypoints/cli/pretrain/pretrain\_invocation.py                              |       12 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/pretrain/services.py                                          |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/publish\_corpus/adapters.py                                   |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/publish\_corpus/composition\_root.py                          |      108 |        0 |       46 |        0 |    100% |           |
| src/emblema/entrypoints/cli/publish\_corpus/known\_corpora.py                             |       26 |        0 |        2 |        0 |    100% |           |
| src/emblema/entrypoints/cli/publish\_corpus/publish\_corpus\_cli.py                       |      107 |        0 |       28 |        0 |    100% |           |
| src/emblema/entrypoints/cli/publish\_corpus/publish\_corpus\_invocation.py                |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/publish\_corpus/services.py                                   |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/serving/adapters.py                                           |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/serving/composition\_root.py                                  |       28 |        0 |        2 |        0 |    100% |           |
| src/emblema/entrypoints/cli/serving/services.py                                           |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/cli/serving/serving\_cli.py                                       |       46 |        0 |        6 |        1 |     98% | 91-\>exit |
| src/emblema/entrypoints/cli/serving/serving\_invocation.py                                |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/configured.py                                                     |       16 |        0 |        4 |        0 |    100% |           |
| src/emblema/entrypoints/known\_ground\_truths.py                                          |       41 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/restored\_backbones.py                                            |       75 |        1 |       14 |        0 |     99% |        66 |
| src/emblema/entrypoints/source\_revision.py                                               |       59 |        0 |       14 |        1 |     99% |   88-\>92 |
| src/emblema/entrypoints/workers/adapters.py                                               |       13 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/workers/campaign\_process.py                                      |       69 |        0 |        2 |        0 |    100% |           |
| src/emblema/entrypoints/workers/campaign\_worker.py                                       |       22 |        0 |        6 |        0 |    100% |           |
| src/emblema/entrypoints/workers/declared\_worker.py                                       |       32 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/workers/general/celery\_app.py                                    |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/workers/general/composition\_root.py                              |       37 |        0 |        2 |        0 |    100% |           |
| src/emblema/entrypoints/workers/known\_arms.py                                            |       24 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/workers/known\_baselines.py                                       |       24 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/workers/known\_detectors.py                                       |       27 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/workers/known\_patch\_models.py                                   |       12 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/workers/ml/celery\_app.py                                         |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/entrypoints/workers/ml/composition\_root.py                                   |       57 |        0 |        2 |        0 |    100% |           |
| src/emblema/entrypoints/workers/services.py                                               |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/artifacts/kept\_candidates.py                             |       18 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/artifacts/kept\_classical\_inference.py                   |       52 |        0 |       10 |        1 |     98% |   79-\>81 |
| src/emblema/evaluation/adapters/artifacts/representation\_bytes.py                        |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/blocks/block\_corpus\_windows.py                          |       24 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/adapters/blocks/published\_corpus\_blocks.py                       |       25 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/blocks/read\_corpus.py                                    |       25 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/adapters/campaigns/campaign\_file.py                               |       78 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/adapters/candidates/backbone\_arm.py                               |       35 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/adapters/candidates/backbone\_arm\_catalogue.py                    |       74 |        3 |       32 |        1 |     96% |59-60, 121 |
| src/emblema/evaluation/adapters/candidates/backbone\_candidate\_provider.py               |       20 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/candidates/classical\_arm.py                              |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/candidates/classical\_baseline\_catalogue.py              |       35 |        2 |        4 |        0 |     95% |     51-52 |
| src/emblema/evaluation/adapters/candidates/classical\_candidate\_provider.py              |       20 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/candidates/detector\_arm.py                               |      157 |        8 |       68 |        4 |     95% |131-132, 136, 141, 175, 188, 328-329 |
| src/emblema/evaluation/adapters/candidates/detector\_candidate\_provider.py               |       24 |       10 |        4 |        0 |     50% |     40-61 |
| src/emblema/evaluation/adapters/candidates/detector\_catalogue.py                         |       65 |        0 |       22 |        0 |    100% |           |
| src/emblema/evaluation/adapters/candidates/patch\_candidate\_provider.py                  |       18 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/candidates/patch\_model\_catalogue.py                     |       46 |        3 |        8 |        0 |     94% |105, 110-111 |
| src/emblema/evaluation/adapters/candidates/routed\_candidate\_catalogue.py                |       19 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/adapters/candidates/routed\_candidate\_provider.py                 |       23 |        2 |        2 |        0 |     92% |     48-49 |
| src/emblema/evaluation/adapters/detection/channel\_departures.py                          |      134 |        0 |       22 |        1 |     99% | 162-\>156 |
| src/emblema/evaluation/adapters/detection/channel\_error\_scales.py                       |       36 |        0 |       10 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/channel\_errors.py                              |       20 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/channel\_local\_detection\_runtime.py           |       66 |        0 |       14 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/channel\_local\_detector.py                     |       43 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/feature\_detector.py                            |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/feature\_detectors.py                           |       35 |        0 |       16 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/feature\_routed\_detection\_runtime.py          |       25 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/hidden\_cells.py                                |       48 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/linear\_cell\_answer.py                         |      110 |        1 |       22 |        1 |     98% |       121 |
| src/emblema/evaluation/adapters/detection/masked\_cells.py                                |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/mean\_distance\_detector.py                     |       51 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/nearest\_neighbour\_detector.py                 |       49 |        2 |        2 |        0 |     96% |   164-165 |
| src/emblema/evaluation/adapters/detection/pretext\_error\_detection\_runtime.py           |      166 |        3 |       36 |        1 |     98% |269-270, 299 |
| src/emblema/evaluation/adapters/detection/pretext\_source.py                              |       15 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/robust\_scale.py                                |       20 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/score\_alarm.py                                 |       43 |        0 |       12 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/shrunk\_covariance.py                           |       25 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/standardisation.py                              |       23 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/subspace\_detector.py                           |       64 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/summaries\_detection\_runtime.py                |       46 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/taught\_gaussian\_detector.py                   |       74 |        2 |       12 |        2 |     95% |    64, 68 |
| src/emblema/evaluation/adapters/detection/taught\_rows.py                                 |       45 |        1 |       16 |        1 |     97% |        37 |
| src/emblema/evaluation/adapters/detection/taught\_trees\_detector.py                      |       76 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/adapters/detection/whitened\_gaussian\_detector.py                 |       42 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/documents/campaign\_candidate\_document.py                |       14 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/documents/campaign\_order\_json.py                        |       31 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/documents/campaign\_order\_result\_json.py                |       24 |        2 |        0 |        0 |     92% |     59-60 |
| src/emblema/evaluation/adapters/documents/cell\_result\_document.py                       |       23 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/documents/downstream\_task\_document.py                   |       61 |        9 |       22 |        5 |     78% |92, 95-96, 104, 107-110, 118 |
| src/emblema/evaluation/adapters/documents/family\_correction\_document.py                 |       15 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/adapters/documents/stored\_document.py                             |       14 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/adapters/features/channel\_aggregated\_features.py                 |       36 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/adapters/features/per\_channel\_features.py                        |       31 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/adapters/features/spectral\_features.py                            |       29 |        0 |        8 |        1 |     97% |   57-\>64 |
| src/emblema/evaluation/adapters/features/window\_features.py                              |       13 |        0 |        6 |        1 |     95% | 29-\>exit |
| src/emblema/evaluation/adapters/features/window\_spectrum.py                              |       54 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/features/window\_statistics.py                            |       37 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/grid/gridded\_tokens.py                                   |       28 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/adapters/grid/regular\_grid.py                                     |       44 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/adapters/handoff/artifact\_store\_campaign\_handoff.py             |       34 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/in\_memory/adaptation\_runtime.py                         |       33 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/adapters/in\_memory/campaign\_handoff.py                           |       46 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/adapters/in\_memory/campaign\_listing.py                           |       32 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/adapters/in\_memory/candidate\_provider.py                         |       43 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/adapters/in\_memory/classical\_runtime.py                          |       40 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/adapters/in\_memory/corpus\_windows.py                             |       28 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/adapters/in\_memory/detection\_runtime.py                          |       41 |        0 |       10 |        0 |    100% |           |
| src/emblema/evaluation/adapters/in\_memory/downstream\_task\_repository.py                |       13 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/in\_memory/evaluation\_campaign\_repository.py            |       43 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/adapters/in\_memory/ground\_truth.py                               |       20 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/adapters/in\_memory/patch\_runtime.py                              |       33 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/adapters/in\_memory/verdict\_memo.py                               |       25 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/adapters/minirocket/fitted\_convolutions.py                        |       88 |        5 |       14 |        3 |     88% |133-134, 163-164, 198 |
| src/emblema/evaluation/adapters/minirocket/minirocket\_classical\_runtime.py              |       56 |        2 |       10 |        3 |     92% |70, 112-\>exit, 126 |
| src/emblema/evaluation/adapters/minirocket/minirocket\_transform.py                       |       72 |        1 |       16 |        1 |     98% |       111 |
| src/emblema/evaluation/adapters/onnx/inference\_candidate.py                              |       14 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/onnx/inference\_graph.py                                  |       93 |        1 |        4 |        0 |     99% |       153 |
| src/emblema/evaluation/adapters/persistence/campaign\_cell\_record.py                     |       46 |        1 |        0 |        0 |     98% |        98 |
| src/emblema/evaluation/adapters/persistence/campaign\_design\_document.py                 |       25 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/persistence/campaign\_listing.py                          |       44 |        7 |        8 |        0 |     83% |     52-58 |
| src/emblema/evaluation/adapters/persistence/campaign\_unit\_error\_record.py              |       27 |        1 |        0 |        0 |     96% |        58 |
| src/emblema/evaluation/adapters/persistence/campaign\_window\_prediction\_record.py       |       30 |        1 |        0 |        0 |     97% |        64 |
| src/emblema/evaluation/adapters/persistence/cell\_result\_rows.py                         |       38 |        0 |       10 |        0 |    100% |           |
| src/emblema/evaluation/adapters/persistence/downstream\_task\_record.py                   |       79 |        1 |       20 |        2 |     97% |182, 195-\>exit |
| src/emblema/evaluation/adapters/persistence/downstream\_task\_repository.py               |       18 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/adapters/persistence/evaluation\_campaign\_record.py               |       40 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/persistence/evaluation\_campaign\_repository.py           |       70 |        1 |       14 |        1 |     98% |        78 |
| src/emblema/evaluation/adapters/persistence/orm.py                                        |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/persistence/task\_unit\_record.py                         |       19 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/readers/cmapss\_ground\_truth.py                          |       48 |        0 |       16 |        0 |    100% |           |
| src/emblema/evaluation/adapters/readers/corpus\_ground\_truths.py                         |       11 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/adapters/readers/esa\_ad\_raw\_ground\_truth.py                    |       98 |        2 |       28 |        0 |     98% |   176-177 |
| src/emblema/evaluation/adapters/readers/opssat\_ad\_ground\_truth.py                      |       49 |        1 |       14 |        0 |     98% |        72 |
| src/emblema/evaluation/adapters/readers/physionet2012\_ground\_truth.py                   |       57 |        1 |       20 |        1 |     97% |        70 |
| src/emblema/evaluation/adapters/readers/physionet2019\_ground\_truth.py                   |       70 |        0 |       28 |        0 |    100% |           |
| src/emblema/evaluation/adapters/readers/skab\_ground\_truth.py                            |       73 |        8 |       28 |        4 |     88% |79-80, 82, 85, 93, 96, 102-103 |
| src/emblema/evaluation/adapters/routing/method\_routed\_classical\_runtime.py             |       22 |        0 |        4 |        1 |     96% | 44-\>exit |
| src/emblema/evaluation/adapters/synthetic/known\_answer.py                                |       23 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/synthetic/known\_ranking.py                               |       73 |        0 |       12 |        0 |    100% |           |
| src/emblema/evaluation/adapters/synthetic/synthetic\_ground\_truth.py                     |       33 |        0 |       10 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/adapted\_backbone.py                                |       82 |        0 |       26 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/attention\_pooling.py                               |       18 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/backbone\_factory.py                                |       22 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/channel\_dropout.py                                 |       16 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/clipped\_values.py                                  |       13 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/early\_stop.py                                      |       63 |        4 |       14 |        3 |     88% |55-56, 76, 86 |
| src/emblema/evaluation/adapters/torch/fitted\_candidate.py                                |       32 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/fitted\_patch\_model.py                             |       40 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/frozen\_embedding.py                                |       34 |        2 |        4 |        2 |     89% |    70, 75 |
| src/emblema/evaluation/adapters/torch/grid\_reading.py                                    |       21 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/layer\_readout.py                                   |       23 |        0 |       10 |        1 |     97% | 58-\>exit |
| src/emblema/evaluation/adapters/torch/layered\_encoder.py                                 |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/logistic\_solution.py                               |       78 |        3 |       14 |        3 |     93% |114, 131-132 |
| src/emblema/evaluation/adapters/torch/lora\_linear.py                                     |       17 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/low\_rank\_adaptation.py                            |       24 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/mean\_pooling.py                                    |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/patch\_transformer.py                               |       36 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/pooling.py                                          |       19 |        0 |        8 |        1 |     96% | 38-\>exit |
| src/emblema/evaluation/adapters/torch/regression\_head.py                                 |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/ridge\_solution.py                                  |       40 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/scheduled\_training.py                              |       45 |        0 |       10 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/statics\_apart\_pooling.py                          |       14 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/summary\_branch.py                                  |       27 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/tail\_pooling.py                                    |       11 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/torch/target\_link.py                                     |       60 |        8 |       26 |        4 |     77% |67-68, 78-79, 88-89, 113-114 |
| src/emblema/evaluation/adapters/torch/torch\_adaptation\_runtime.py                       |      188 |        3 |       44 |        2 |     97% |352, 479-480 |
| src/emblema/evaluation/adapters/torch/torch\_detection\_runtime.py                        |       93 |        3 |       18 |        1 |     95% |   155-157 |
| src/emblema/evaluation/adapters/torch/torch\_patch\_runtime.py                            |       57 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/adapters/xgboost/fitted\_baseline.py                               |       34 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/adapters/xgboost/xgboost\_classical\_runtime.py                    |       87 |        4 |       22 |        3 |     90% |113-\>exit, 170-171, 183-184 |
| src/emblema/evaluation/api/campaign\_routes.py                                            |       40 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/api/evaluation\_refusals.py                                        |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/api/schemas/campaign\_detail.py                                    |       11 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/api/schemas/campaign\_resource.py                                  |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/api/schemas/campaign\_run\_resource.py                             |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/api/schemas/candidate\_curve\_resource.py                          |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/api/schemas/comparison\_resource.py                                |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/api/schemas/verdict\_resource.py                                   |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/application/assemblers/campaign\_completed\_assembler.py           |       45 |        0 |        8 |        1 |     98% |125-\>exit |
| src/emblema/evaluation/application/read\_models/campaign\_run.py                          |       11 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/application/read\_models/campaign\_summary.py                      |       14 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/application/read\_models/campaign\_view.py                         |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/application/read\_models/candidate\_curve.py                       |       29 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/application/read\_models/comparison\_view.py                       |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/application/read\_models/verdict\_view.py                          |       11 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/accept\_campaign\_order\_result.py          |       16 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/advance\_campaign.py                        |       30 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/announce\_campaign.py                       |       22 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/complete\_campaign.py                       |       29 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/define\_campaign.py                         |       60 |        1 |       16 |        1 |     97% |       182 |
| src/emblema/evaluation/application/use\_cases/define\_downstream\_task.py                 |       34 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/draw\_detection\_windows.py                 |       48 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/draw\_label\_budget.py                      |       25 |        1 |        2 |        1 |     93% |        64 |
| src/emblema/evaluation/application/use\_cases/draw\_run\_labels.py                        |       45 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/fulfil\_campaign\_order.py                  |       44 |        1 |       10 |        1 |     96% |       111 |
| src/emblema/evaluation/application/use\_cases/list\_campaign\_runs.py                     |       35 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/list\_campaigns.py                          |       34 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/open\_test\_split.py                        |       23 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/order\_campaign\_cells.py                   |       21 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/record\_cell\_result.py                     |       30 |        1 |        8 |        1 |     95% |        68 |
| src/emblema/evaluation/application/use\_cases/run\_adaptation.py                          |       21 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/run\_campaign\_cell.py                      |       23 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/run\_classical\_fit.py                      |       32 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/run\_detection.py                           |       20 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/run\_patch\_training.py                     |       21 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/select\_tuned\_variants.py                  |       12 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/application/use\_cases/view\_campaign.py                           |       32 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/contracts/candidate\_kind.py                                       |       14 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/contracts/candidate\_metric.py                                     |       14 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/contracts/candidate\_standing.py                                   |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/contracts/evaluated\_candidate.py                                  |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/contracts/events.py                                                |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/contracts/exceptions.py                                            |       11 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/contracts/identifiers.py                                           |       14 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/contracts/inference\_graph\_signature.py                           |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/contracts/kept\_candidate\_inference.py                            |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/contracts/kept\_candidate\_manifest.py                             |       24 |        0 |       10 |        0 |    100% |           |
| src/emblema/evaluation/contracts/kept\_candidate\_manifest\_json.py                       |       69 |        3 |       16 |        3 |     93% |117, 133, 141 |
| src/emblema/evaluation/contracts/kept\_representation.py                                  |       11 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/campaign/campaign\_candidate.py                             |       16 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/campaign/campaign\_cell.py                                  |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/campaign/campaign\_design.py                                |       91 |        2 |       46 |        2 |     97% |    87, 90 |
| src/emblema/evaluation/domain/campaign/campaign\_overview.py                              |       27 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/campaign/campaign\_position.py                              |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/campaign/campaign\_reading.py                               |      109 |        1 |       28 |        4 |     96% |107-\>106, 139-\>exit, 207, 319-\>exit |
| src/emblema/evaluation/domain/campaign/campaign\_verdict.py                               |       86 |        0 |       32 |        1 |     99% |117-\>exit |
| src/emblema/evaluation/domain/campaign/candidate\_comparison.py                           |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/campaign/candidate\_evaluation.py                           |       15 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/campaign/candidate\_method.py                               |       40 |        0 |       12 |        0 |    100% |           |
| src/emblema/evaluation/domain/campaign/cell\_result.py                                    |       55 |        1 |       20 |        2 |     96% |102-\>exit, 113 |
| src/emblema/evaluation/domain/campaign/compute\_budget.py                                 |       17 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/domain/campaign/evaluation\_campaign.py                            |       89 |        0 |       36 |        0 |    100% |           |
| src/emblema/evaluation/domain/classical/boosted\_trees.py                                 |       21 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/domain/classical/classical\_method.py                              |        3 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/classical/classical\_recipe.py                              |       14 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/classical/feature\_scheme.py                                |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/classical/fitting\_source.py                                |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/classical/gradient\_boosting\_spec.py                       |       19 |        0 |       14 |        0 |    100% |           |
| src/emblema/evaluation/domain/classical/minirocket\_spec.py                               |       18 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/classical/random\_convolutions.py                           |       22 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/domain/classical/ridge\_spec.py                                    |       14 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/domain/detection/channel\_history.py                               |       20 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/domain/detection/channel\_reduction.py                             |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/detection/departure\_cells.py                               |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/detection/detection\_windows.py                             |       20 |        0 |       10 |        0 |    100% |           |
| src/emblema/evaluation/domain/detection/detector\_features.py                             |       22 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/detection/detector\_recipe.py                               |       74 |        0 |       40 |        0 |    100% |           |
| src/emblema/evaluation/domain/detection/encoder\_reading.py                               |       20 |        0 |       10 |        0 |    100% |           |
| src/emblema/evaluation/domain/detection/error\_normalisation.py                           |       12 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/detection/hidden\_cells\_choice.py                          |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/detection/pretext\_asking.py                                |       15 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/detection/score\_distance.py                                |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/detection/score\_reference.py                               |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/detection/taught\_events.py                                 |       30 |        1 |       12 |        1 |     95% |        41 |
| src/emblema/evaluation/domain/detection/taught\_head.py                                   |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/exceptions.py                                               |      126 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/handoff/campaign\_order.py                                  |       42 |        0 |       18 |        0 |    100% |           |
| src/emblema/evaluation/domain/handoff/campaign\_order\_result.py                          |       22 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/domain/handoff/order\_lane.py                                      |       21 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/domain/heads/head\_pooling.py                                      |       50 |        0 |       14 |        0 |    100% |           |
| src/emblema/evaluation/domain/heads/outcome\_folds.py                                     |       37 |        0 |       14 |        0 |    100% |           |
| src/emblema/evaluation/domain/heads/ridge\_penalties.py                                   |       15 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/domain/identifiers.py                                              |        9 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/domain/labels/anomaly\_scheme.py                                   |       24 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/domain/labels/class\_strata.py                                     |       27 |        0 |       10 |        0 |    100% |           |
| src/emblema/evaluation/domain/labels/forecast\_scheme.py                                  |       21 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/labels/label\_budget.py                                     |       32 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/domain/labels/label\_sample.py                                     |       30 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/labels/label\_scheme.py                                     |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/labels/labelled\_window.py                                  |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/labels/outcome\_scheme.py                                   |       20 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/labels/remaining\_life\_scheme.py                           |       20 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/labels/run\_labels.py                                       |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/labels/stratification.py                                    |        3 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/labels/target\_bins.py                                      |       35 |        0 |       14 |        1 |     98% |   84-\>83 |
| src/emblema/evaluation/domain/labels/target\_kind.py                                      |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/labels/task\_window.py                                      |       11 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/patching/patch\_model\_spec.py                              |       32 |        1 |       16 |        1 |     96% |        92 |
| src/emblema/evaluation/domain/patching/patch\_plan.py                                     |       13 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/domain/scoring/anomaly\_ranking.py                                 |      109 |        1 |       46 |        1 |     99% |        83 |
| src/emblema/evaluation/domain/scoring/error\_measure.py                                   |       19 |        0 |        8 |        1 |     96% | 44-\>exit |
| src/emblema/evaluation/domain/scoring/scored\_outcome.py                                  |       21 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/domain/scoring/tied\_sweep.py                                      |      104 |        0 |       18 |        0 |    100% |           |
| src/emblema/evaluation/domain/scoring/unit\_counts.py                                     |       13 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/scoring/unit\_error.py                                      |       32 |        0 |       10 |        0 |    100% |           |
| src/emblema/evaluation/domain/scoring/window\_prediction.py                               |       13 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/scoring/window\_ranking.py                                  |       54 |        2 |       14 |        2 |     94% |    49, 53 |
| src/emblema/evaluation/domain/statistics/anomaly\_interaction.py                          |       28 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/benjamini\_hochberg\_correction.py               |       29 |        0 |       16 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/bootstrap\_interval.py                           |       20 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/comparison\_rules.py                             |       45 |        0 |       20 |        1 |     98% |   58-\>60 |
| src/emblema/evaluation/domain/statistics/comparison\_verdict.py                           |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/contrast\_reading.py                             |       15 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/crossed\_group\_reading.py                       |       13 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/crossed\_unit\_bootstrap.py                      |       35 |        0 |       12 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/crossed\_unit\_reading.py                        |       25 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/crossed\_unit\_rules.py                          |       30 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/crossed\_units.py                                |       57 |        0 |       26 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/detection\_threshold.py                          |       21 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/error\_over\_repeats.py                          |       28 |        0 |       16 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/family\_correction.py                            |        3 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/holm\_correction.py                              |       27 |        0 |       14 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/outcome\_level.py                                |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/paired\_anomaly\_rankings.py                     |       59 |        0 |       10 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/paired\_difference.py                            |       24 |        0 |       10 |        1 |     97% |   49-\>51 |
| src/emblema/evaluation/domain/statistics/paired\_event\_recalls.py                        |       50 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/paired\_reading.py                               |       28 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/paired\_unit\_bootstrap.py                       |       41 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/paired\_unit\_errors.py                          |       73 |        0 |       22 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/paired\_unit\_rankings.py                        |       59 |        1 |       10 |        0 |     99% |       110 |
| src/emblema/evaluation/domain/statistics/paired\_units.py                                 |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/practical\_floor.py                              |       23 |        0 |        8 |        1 |     97% |   50-\>52 |
| src/emblema/evaluation/domain/statistics/pretraining\_spread.py                           |       21 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/rate\_choice.py                                  |       41 |        0 |       14 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/resampled.py                                     |        3 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/student\_t.py                                    |       61 |        0 |       28 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/threshold\_kind.py                               |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/two\_level\_bootstrap.py                         |       47 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/domain/statistics/uncertainty\_decomposition.py                    |       14 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/task/corpus\_sides.py                                       |       16 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/domain/task/downstream\_task.py                                    |       94 |        0 |       40 |        1 |     99% |158-\>exit |
| src/emblema/evaluation/domain/task/evaluation\_protocol.py                                |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/task/frozen\_test\_split.py                                 |       10 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/task/inner\_holdout.py                                      |       20 |        0 |        4 |        0 |    100% |           |
| src/emblema/evaluation/domain/task/run\_purpose.py                                        |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/task/task\_split.py                                         |       15 |        0 |        8 |        0 |    100% |           |
| src/emblema/evaluation/domain/task/task\_windows.py                                       |       18 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/domain/transfer/adaptation\_outcome.py                             |       36 |        4 |       20 |        4 |     86% |90, 94, 100, 111 |
| src/emblema/evaluation/domain/transfer/adaptation\_plan.py                                |       79 |        0 |       46 |        0 |    100% |           |
| src/emblema/evaluation/domain/transfer/adaptation\_schedule.py                            |       39 |        1 |       20 |        1 |     97% |       136 |
| src/emblema/evaluation/domain/transfer/encoder\_setting.py                                |      144 |        1 |       70 |        1 |     99% |       209 |
| src/emblema/evaluation/domain/transfer/encoder\_shape.py                                  |       11 |        0 |        6 |        0 |    100% |           |
| src/emblema/evaluation/domain/transfer/layer\_reading.py                                  |       38 |        0 |       12 |        0 |    100% |           |
| src/emblema/evaluation/domain/transfer/lora\_spec.py                                      |       22 |        0 |       14 |        0 |    100% |           |
| src/emblema/evaluation/domain/transfer/remaining\_life\_metrics.py                        |       46 |        0 |       18 |        0 |    100% |           |
| src/emblema/evaluation/domain/transfer/training\_regime.py                                |       91 |        0 |       36 |        0 |    100% |           |
| src/emblema/evaluation/domain/transfer/transfer\_mode.py                                  |       30 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/domain/tuning/candidate\_variant.py                                |       49 |        1 |       26 |        1 |     97% |        35 |
| src/emblema/evaluation/domain/tuning/knob.py                                              |       13 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/domain/tuning/one\_standard\_error\_rule.py                        |       20 |        1 |        4 |        1 |     92% |        55 |
| src/emblema/evaluation/domain/tuning/tuned\_choice.py                                     |       10 |        0 |        2 |        0 |    100% |           |
| src/emblema/evaluation/ports/adaptation\_runtime.py                                       |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/ports/campaign\_handoff.py                                         |       11 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/ports/campaign\_listing.py                                         |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/ports/candidate\_catalogue.py                                      |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/ports/candidate\_provider.py                                       |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/ports/classical\_runtime.py                                        |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/ports/corpus\_windows.py                                           |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/ports/detection\_runtime.py                                        |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/ports/downstream\_task\_repository.py                              |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/ports/evaluation\_campaign\_repository.py                          |       12 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/ports/ground\_truth.py                                             |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/ports/patch\_runtime.py                                            |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/evaluation/ports/verdict\_memo.py                                             |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/blocks/block\_training\_corpus\_reader.py                |       64 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/adapters/diagnostics/channel\_series.py                           |       36 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/adapters/diagnostics/cross\_channel\_ridge\_baseline.py           |       47 |        0 |       10 |        0 |    100% |           |
| src/emblema/pretraining/adapters/diagnostics/latent\_channel\_baseline.py                 |       23 |        0 |        6 |        0 |    100% |           |
| src/emblema/pretraining/adapters/diagnostics/latent\_interpolation\_baseline.py           |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/diagnostics/latent\_nearest\_baseline.py                 |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/diagnostics/linear\_interpolation\_baseline.py           |       19 |        0 |        6 |        0 |    100% |           |
| src/emblema/pretraining/adapters/diagnostics/own\_and\_cross\_channel\_ridge\_baseline.py |       63 |        0 |       16 |        1 |     99% | 131-\>129 |
| src/emblema/pretraining/adapters/diagnostics/ridge\_regression.py                         |       24 |        0 |       10 |        0 |    100% |           |
| src/emblema/pretraining/adapters/diagnostics/spectral\_recovery.py                        |       57 |        0 |       10 |        0 |    100% |           |
| src/emblema/pretraining/adapters/diagnostics/triviality\_diagnostic.py                    |       61 |        0 |       16 |        0 |    100% |           |
| src/emblema/pretraining/adapters/diagnostics/unit\_bootstrap.py                           |       39 |        0 |        8 |        0 |    100% |           |
| src/emblema/pretraining/adapters/diagnostics/window\_arrays.py                            |       19 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/documents/experiment\_configuration\_document.py         |       49 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/adapters/documents/fields.py                                      |       72 |        0 |       14 |        0 |    100% |           |
| src/emblema/pretraining/adapters/documents/pretraining\_order\_json.py                    |       30 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/adapters/documents/pretraining\_result\_json.py                   |       47 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/adapters/encoder/encoder\_block.py                                |       15 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/encoder/fourier\_time\_encoding.py                       |       15 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/encoder/grown\_channel\_embedding.py                     |       24 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/adapters/encoder/learned\_channel\_embedding.py                   |       14 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/encoder/learned\_time\_encoding.py                       |       17 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/encoder/nonlinear\_value\_embedding.py                   |       11 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/encoder/self\_attention.py                               |       21 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/encoder/set\_encoder.py                                  |       48 |        0 |        8 |        0 |    100% |           |
| src/emblema/pretraining/adapters/encoder/tier\_architecture.py                            |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/experiments/experiment\_file.py                          |      105 |        0 |        8 |        0 |    100% |           |
| src/emblema/pretraining/adapters/handoff/artifact\_store\_handoff\_exchange.py            |       20 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/handoff/handoff\_training\_runtime.py                    |       19 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/adapters/in\_memory/backbone\_repository.py                       |       19 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/adapters/in\_memory/experiment\_tracker.py                        |       27 |        0 |        6 |        0 |    100% |           |
| src/emblema/pretraining/adapters/in\_memory/handoff\_exchange.py                          |       33 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/adapters/in\_memory/training\_corpus\_reader.py                   |       36 |        0 |        6 |        0 |    100% |           |
| src/emblema/pretraining/adapters/in\_memory/training\_runtime.py                          |       60 |        0 |       14 |        0 |    100% |           |
| src/emblema/pretraining/adapters/mlflow/mlflow\_experiment\_tracker.py                    |       40 |        0 |       10 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/cell\_reconstruction.py                        |       84 |        0 |       10 |        1 |     99% | 112-\>131 |
| src/emblema/pretraining/adapters/objective/cell\_tensors.py                               |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/contrast\_projection.py                        |       11 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/contrastive\_loss.py                           |       30 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/contrastive\_reconstruction.py                 |       42 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/latent\_prediction.py                          |       54 |        0 |        8 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/latent\_prediction\_loss.py                    |       24 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/latent\_predictor.py                           |       21 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/masked\_reconstruction.py                      |       30 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/objective\_score.py                            |       19 |        0 |        6 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/objective\_shape.py                            |       44 |        0 |       16 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/pretext\_reading.py                            |      126 |        1 |       32 |        1 |     99% |       117 |
| src/emblema/pretraining/adapters/objective/pretraining\_objective.py                      |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/reconstruction\_decoder.py                     |       31 |        1 |        6 |        1 |     95% |        38 |
| src/emblema/pretraining/adapters/objective/reconstruction\_loss.py                        |       30 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/summary\_loss.py                               |       46 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/summary\_reconstruction.py                     |       38 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/token\_masking.py                              |       50 |        0 |        6 |        0 |    100% |           |
| src/emblema/pretraining/adapters/objective/token\_masks.py                                |       23 |        0 |        8 |        0 |    100% |           |
| src/emblema/pretraining/adapters/persistence/backbone\_record.py                          |       51 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/adapters/persistence/backbone\_repository.py                      |       25 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/adapters/persistence/orm.py                                       |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/persistence/pretraining\_input\_record.py                |       29 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/training/batch\_layout.py                                |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/training/cell\_batches.py                                |       26 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/adapters/training/cell\_windows.py                                |       14 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/training/device\_generator.py                            |       14 |        3 |        4 |        1 |     67% | 22, 31-32 |
| src/emblema/pretraining/adapters/training/devices.py                                      |        5 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/adapters/training/exceptions.py                                   |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/training/joined\_cell\_batches.py                        |       39 |        1 |        4 |        1 |     95% |        43 |
| src/emblema/pretraining/adapters/training/joined\_cell\_windows.py                        |       16 |        2 |        0 |        0 |     88% |     36-39 |
| src/emblema/pretraining/adapters/training/joined\_sides.py                                |       16 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/adapters/training/raw\_batches.py                                 |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/adapters/training/torch\_precision.py                             |       26 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/adapters/training/torch\_training\_runtime.py                     |      285 |        0 |       74 |        1 |     99% | 513-\>515 |
| src/emblema/pretraining/adapters/training/trained\_model.py                               |       70 |        2 |       14 |        2 |     95% |  295, 301 |
| src/emblema/pretraining/adapters/training/training\_checkpoint.py                         |       42 |        0 |       10 |        0 |    100% |           |
| src/emblema/pretraining/application/use\_cases/accept\_pretraining\_result.py             |       30 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/application/use\_cases/assess\_reconstruction\_run.py             |       11 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/application/use\_cases/fulfil\_pretraining\_order.py              |       22 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/application/use\_cases/order\_pretraining.py                      |       48 |        0 |       12 |        0 |    100% |           |
| src/emblema/pretraining/application/use\_cases/pretrain\_backbone.py                      |       28 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/domain/assessment/assessment.py                                   |       31 |        0 |        8 |        0 |    100% |           |
| src/emblema/pretraining/domain/assessment/check.py                                        |       42 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/domain/assessment/curve.py                                        |        3 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/domain/assessment/decision.py                                     |       34 |        0 |       10 |        0 |    100% |           |
| src/emblema/pretraining/domain/assessment/interval.py                                     |       18 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/domain/assessment/kind\_summary.py                                |       20 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/domain/assessment/mask\_kind\_tally.py                            |       12 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/domain/assessment/results.py                                      |       16 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/domain/assessment/rules.py                                        |      115 |        0 |       24 |        0 |    100% |           |
| src/emblema/pretraining/domain/assessment/spectrum.py                                     |       12 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/domain/assessment/summarised\_run.py                              |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/domain/backbone/backbone.py                                       |       63 |        0 |       24 |        0 |    100% |           |
| src/emblema/pretraining/domain/backbone/pretraining\_input.py                             |       12 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/domain/encoder\_architecture.py                                   |       43 |        0 |       14 |        0 |    100% |           |
| src/emblema/pretraining/domain/exceptions.py                                              |       67 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/domain/handoff/pretraining\_order.py                              |       29 |        0 |       12 |        0 |    100% |           |
| src/emblema/pretraining/domain/handoff/pretraining\_result.py                             |       51 |        0 |       16 |        0 |    100% |           |
| src/emblema/pretraining/domain/identifiers.py                                             |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/domain/mask\_kind.py                                              |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/domain/masking\_strategy.py                                       |       46 |        0 |       18 |        0 |    100% |           |
| src/emblema/pretraining/domain/saturation/saturation\_curve.py                            |       22 |        0 |        8 |        0 |    100% |           |
| src/emblema/pretraining/domain/saturation/saturation\_point.py                            |       27 |        0 |       14 |        0 |    100% |           |
| src/emblema/pretraining/domain/saturation/saturation\_verdict.py                          |       25 |        0 |        6 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/checkpoint\_policy.py                             |       11 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/contrastive\_term.py                              |       33 |        0 |       12 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/corpus\_fraction.py                               |       10 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/corpus\_passes.py                                 |        9 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/corpus\_share.py                                  |       22 |        0 |        6 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/corpus\_validation.py                             |       17 |        0 |        8 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/epoch\_outcome.py                                 |       30 |        0 |       12 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/experiment\_configuration.py                      |       91 |        0 |       34 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/objective\_loss.py                                |       26 |        0 |       10 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/objective\_target.py                              |       43 |        0 |       18 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/observation\_term.py                              |       27 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/precision.py                                      |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/run\_position.py                                  |       16 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/run\_signature.py                                 |       26 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/summary\_term.py                                  |       20 |        0 |        2 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/trained\_parameters.py                            |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/training\_budget.py                               |       32 |        0 |       16 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/training\_corpus.py                               |       33 |        0 |       10 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/training\_corpus\_shape.py                        |       13 |        0 |        8 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/training\_mixture.py                              |       31 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/training\_mixture\_shape.py                       |       21 |        0 |        6 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/training\_outcome.py                              |       24 |        0 |        8 |        0 |    100% |           |
| src/emblema/pretraining/domain/training/window\_place.py                                  |       10 |        0 |        4 |        0 |    100% |           |
| src/emblema/pretraining/ports/backbone\_repository.py                                     |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/ports/experiment\_tracker.py                                      |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/ports/handoff\_exchange.py                                        |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/ports/mask\_kind\_summariser.py                                   |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/ports/training\_corpus\_reader.py                                 |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/pretraining/ports/training\_runtime.py                                        |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/adapters/acl/evaluation.py                                            |       21 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/adapters/in\_memory/inference\_runtime.py                             |       31 |        0 |        2 |        0 |    100% |           |
| src/emblema/serving/adapters/in\_memory/promotable\_artifact\_repository.py               |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/adapters/in\_memory/served\_model\_listing.py                         |       21 |        0 |        4 |        0 |    100% |           |
| src/emblema/serving/adapters/in\_memory/served\_model\_repository.py                      |       18 |        0 |        2 |        0 |    100% |           |
| src/emblema/serving/adapters/onnx/onnx\_graph\_inference.py                               |       77 |        0 |       16 |        0 |    100% |           |
| src/emblema/serving/adapters/onnx/weighted\_semaphore.py                                  |       53 |        0 |       10 |        0 |    100% |           |
| src/emblema/serving/adapters/persistence/campaign\_score\_record.py                       |       22 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/adapters/persistence/orm.py                                           |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/adapters/persistence/promotable\_artifact\_record.py                  |       34 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/adapters/persistence/promotable\_artifact\_repository.py              |       15 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/adapters/persistence/served\_model\_listing.py                        |       25 |        0 |        6 |        0 |    100% |           |
| src/emblema/serving/adapters/persistence/served\_model\_record.py                         |       33 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/adapters/persistence/served\_model\_repository.py                     |       28 |        1 |        4 |        1 |     94% |        41 |
| src/emblema/serving/adapters/routing/format\_routed\_inference\_runtime.py                |       81 |        0 |       16 |        0 |    100% |           |
| src/emblema/serving/api/promotion\_routes.py                                              |       27 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/api/schemas/embeddings\_resource.py                                   |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/api/schemas/inference\_request.py                                     |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/api/schemas/model\_input\_resource.py                                 |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/api/schemas/observed\_window\_body.py                                 |       18 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/api/schemas/predictions\_resource.py                                  |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/api/schemas/promoted\_model\_resource.py                              |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/api/schemas/promotion\_request.py                                     |       28 |        2 |        4 |        2 |     88% |    34, 41 |
| src/emblema/serving/api/schemas/served\_model\_detail.py                                  |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/api/schemas/served\_model\_resource.py                                |       11 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/api/served\_model\_routes.py                                          |       51 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/api/serving\_refusals.py                                              |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/application/admission/prepared\_window.py                             |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/application/admission/window\_admission.py                            |       38 |        0 |        4 |        0 |    100% |           |
| src/emblema/serving/application/authorisation/promotion\_policy.py                        |       15 |        0 |        2 |        0 |    100% |           |
| src/emblema/serving/application/read\_models/embedded\_window.py                          |        8 |        0 |        2 |        0 |    100% |           |
| src/emblema/serving/application/read\_models/embeddings.py                                |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/application/read\_models/model\_input\_view.py                        |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/application/read\_models/predicted\_window.py                         |        8 |        0 |        2 |        0 |    100% |           |
| src/emblema/serving/application/read\_models/predictions.py                               |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/application/read\_models/served\_model\_summary.py                    |       14 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/application/read\_models/served\_model\_view.py                       |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/application/use\_cases/embed\_windows.py                              |       21 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/application/use\_cases/list\_served\_models.py                        |       36 |        0 |        2 |        0 |    100% |           |
| src/emblema/serving/application/use\_cases/predict\_windows.py                            |       21 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/application/use\_cases/promote\_artifact.py                           |       53 |        0 |       10 |        0 |    100% |           |
| src/emblema/serving/application/use\_cases/record\_promotable\_artifacts.py               |       11 |        0 |        2 |        0 |    100% |           |
| src/emblema/serving/application/use\_cases/view\_served\_model.py                         |       16 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/application/use\_cases/withdraw\_served\_model.py                     |       17 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/domain/admitted\_window.py                                            |       14 |        0 |        4 |        0 |    100% |           |
| src/emblema/serving/domain/artifact\_origin.py                                            |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/domain/campaign\_score.py                                             |       14 |        0 |        8 |        0 |    100% |           |
| src/emblema/serving/domain/exceptions.py                                                  |       27 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/domain/identifiers.py                                                 |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/domain/inference\_budget.py                                           |       28 |        0 |       10 |        0 |    100% |           |
| src/emblema/serving/domain/inference\_limits.py                                           |       16 |        0 |       10 |        0 |    100% |           |
| src/emblema/serving/domain/model\_input.py                                                |       36 |        0 |       10 |        0 |    100% |           |
| src/emblema/serving/domain/promotable\_artifact.py                                        |       14 |        0 |        2 |        0 |    100% |           |
| src/emblema/serving/domain/served\_model.py                                               |       33 |        0 |       10 |        0 |    100% |           |
| src/emblema/serving/domain/served\_model\_position.py                                     |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/domain/served\_model\_state.py                                        |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/ports/inference\_runtime.py                                           |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/ports/promotable\_artifact\_repository.py                             |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/ports/served\_model\_listing.py                                       |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/serving/ports/served\_model\_repository.py                                    |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/arrays/binned\_tokens.py                                      |      131 |        0 |       18 |        0 |    100% |           |
| src/emblema/shared/adapters/arrays/exceptions.py                                          |        2 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/arrays/joined\_cells.py                                       |       48 |        0 |        8 |        0 |    100% |           |
| src/emblema/shared/adapters/arrays/joined\_windows.py                                     |       82 |        0 |       26 |        0 |    100% |           |
| src/emblema/shared/adapters/arrays/laid\_window.py                                        |       28 |        0 |        4 |        0 |    100% |           |
| src/emblema/shared/adapters/arrays/raw\_tokens.py                                         |       17 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/arrays/steps.py                                               |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/arrays/token\_batch.py                                        |       41 |        0 |        6 |        0 |    100% |           |
| src/emblema/shared/adapters/arrays/window\_layout.py                                      |       13 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/identity/jwt\_identity\_provider.py                           |       52 |        0 |        6 |        0 |    100% |           |
| src/emblema/shared/adapters/identity/static\_token\_identity\_provider.py                 |       16 |        0 |        8 |        0 |    100% |           |
| src/emblema/shared/adapters/in\_memory/artifact\_store.py                                 |       28 |        0 |        6 |        0 |    100% |           |
| src/emblema/shared/adapters/in\_memory/clock.py                                           |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/in\_memory/event\_publisher.py                                |        8 |        0 |        2 |        0 |    100% |           |
| src/emblema/shared/adapters/in\_memory/event\_subscriber.py                               |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/in\_memory/id\_generator.py                                   |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/loaders/interleaved\_loader.py                                |       28 |        0 |        6 |        0 |    100% |           |
| src/emblema/shared/adapters/loaders/seeded\_shuffle\_sampler.py                           |       23 |        0 |        6 |        0 |    100% |           |
| src/emblema/shared/adapters/loaders/window\_dataset.py                                    |       11 |        0 |        2 |        0 |    100% |           |
| src/emblema/shared/adapters/loaders/window\_loader.py                                     |       21 |        0 |        2 |        0 |    100% |           |
| src/emblema/shared/adapters/persistence/datetimes.py                                      |        7 |        0 |        2 |        0 |    100% |           |
| src/emblema/shared/adapters/persistence/naming.py                                         |        2 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/queues/celery\_application.py                                 |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/queues/celery\_job\_queue.py                                  |       12 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/queues/immediate\_job\_queue.py                               |       14 |        0 |        2 |        0 |    100% |           |
| src/emblema/shared/adapters/storage/files.py                                              |       58 |        0 |       12 |        0 |    100% |           |
| src/emblema/shared/adapters/storage/layout.py                                             |       11 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/storage/local\_directory.py                                   |       55 |        0 |       10 |        0 |    100% |           |
| src/emblema/shared/adapters/storage/s3.py                                                 |       72 |        0 |       16 |        1 |     99% |   85-\>90 |
| src/emblema/shared/adapters/synthetic/dials.py                                            |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/synthetic/draws.py                                            |       16 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/synthetic/latent\_factor\_process.py                          |       26 |        0 |        2 |        0 |    100% |           |
| src/emblema/shared/adapters/synthetic/layouts.py                                          |       13 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/synthetic/sensor\_layout.py                                   |       29 |        0 |        4 |        0 |    100% |           |
| src/emblema/shared/adapters/synthetic/sensor\_signal.py                                   |       35 |        0 |        2 |        0 |    100% |           |
| src/emblema/shared/adapters/system/clock.py                                               |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/system/id\_generator.py                                       |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/tensors/grown\_parameters.py                                  |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/tensors/masked\_mean\_pooling.py                              |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/tensors/token\_tensors.py                                     |       33 |        0 |        4 |        0 |    100% |           |
| src/emblema/shared/adapters/windows/block\_workspace.py                                   |       22 |        0 |        4 |        0 |    100% |           |
| src/emblema/shared/adapters/windows/exceptions.py                                         |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/windows/format.py                                             |       29 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/adapters/windows/window\_block.py                                      |       84 |        0 |       12 |        0 |    100% |           |
| src/emblema/shared/adapters/windows/window\_block\_writer.py                              |      119 |        0 |       26 |        1 |     99% | 253-\>257 |
| src/emblema/shared/api/bearer\_authentication.py                                          |       30 |        0 |        4 |        0 |    100% |           |
| src/emblema/shared/api/cursor\_page.py                                                    |       10 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/api/cursor\_token.py                                                   |       25 |        0 |        4 |        0 |    100% |           |
| src/emblema/shared/api/page\_request.py                                                   |       18 |        0 |        2 |        0 |    100% |           |
| src/emblema/shared/api/problem.py                                                         |       12 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/api/request\_rate\_limit.py                                            |       46 |        0 |       12 |        0 |    100% |           |
| src/emblema/shared/events/domain\_event.py                                                |        8 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/jobs/job\_argument.py                                                  |        1 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/jobs/queued\_job.py                                                    |        6 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/jobs/worker\_pool.py                                                   |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/kernel/artifacts.py                                                    |        8 |        0 |        2 |        0 |    100% |           |
| src/emblema/shared/kernel/checksums.py                                                    |       42 |        0 |        8 |        0 |    100% |           |
| src/emblema/shared/kernel/compute.py                                                      |        5 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/kernel/exceptions.py                                                   |       20 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/kernel/identifiers.py                                                  |       17 |        0 |        2 |        0 |    100% |           |
| src/emblema/shared/kernel/identity/principal.py                                           |       11 |        0 |        2 |        0 |    100% |           |
| src/emblema/shared/kernel/identity/scope.py                                               |       12 |        0 |        2 |        0 |    100% |           |
| src/emblema/shared/kernel/learning\_rate\_schedule.py                                     |       21 |        0 |       10 |        0 |    100% |           |
| src/emblema/shared/kernel/ordering.py                                                     |       10 |        0 |        2 |        0 |    100% |           |
| src/emblema/shared/kernel/paging/cursor.py                                                |       11 |        0 |        4 |        0 |    100% |           |
| src/emblema/shared/kernel/paging/page.py                                                  |        8 |        0 |        2 |        0 |    100% |           |
| src/emblema/shared/kernel/retention.py                                                    |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/kernel/sampling.py                                                     |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/kernel/timestamps.py                                                   |       11 |        0 |        4 |        0 |    100% |           |
| src/emblema/shared/kernel/tokens.py                                                       |       48 |        0 |       20 |        0 |    100% |           |
| src/emblema/shared/ports/artifact\_store.py                                               |        9 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/ports/clock.py                                                         |        3 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/ports/event\_publisher.py                                              |        3 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/ports/event\_subscriber.py                                             |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/ports/exceptions.py                                                    |        7 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/ports/id\_generator.py                                                 |        3 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/ports/identity\_provider.py                                            |        4 |        0 |        0 |        0 |    100% |           |
| src/emblema/shared/ports/job\_queue.py                                                    |        4 |        0 |        0 |        0 |    100% |           |
| **TOTAL**                                                                                 | **23453** |  **185** | **4854** |  **123** | **99%** |           |

133 empty files skipped.


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/lstasiak/emblema/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/lstasiak/emblema/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/lstasiak/emblema/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/lstasiak/emblema/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Flstasiak%2Femblema%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/lstasiak/emblema/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.