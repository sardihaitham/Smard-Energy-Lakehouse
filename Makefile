# ">" instead of tabs, so this file survives copy-paste
.RECIPEPREFIX = >

.PHONY: install download bronze silver gold forecast pipeline dashboard test lint

install:
> pip install -e ".[dev,dashboard]"

download:
> python scripts/download.py

bronze:
> python scripts/build_bronze.py

silver:
> python scripts/build_silver.py

gold:
> python scripts/build_gold.py

forecast:
> python scripts/train_forecast.py

pipeline: download bronze silver gold forecast

dashboard:
> streamlit run dashboard/app.py

test:
> pytest -q

lint:
> ruff check .
