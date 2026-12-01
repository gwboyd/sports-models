# Archived NBA first-basket experiment

`first_bucket_model_production-2.ipynb` is retained for historical reference, not as an executable production workflow.
It depends on CSV inputs that are absent from this repository, references undefined intermediate variables, and
loads the 2022–23 training file into both the 2022–23 and 2023–24 inputs. Its reported random-split evaluation is not
reliable evidence for a current model. Rebuilding it requires recovering the original inputs, correcting the season
population, and validating by time and game before producing new picks.

The NBA read/upload API and `/models/nba` frontend remain supported. This archive is excluded from Lambda packaging.
