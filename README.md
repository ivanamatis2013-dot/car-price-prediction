# Used Car Price Prediction

Regresioni projekat za predikciju cene polovnih automobila u USD (`priceUSD`) na osnovu datog skupa `cars.csv`.

## Struktura
- `data/cars.csv` — originalni skup podataka
- `notebooks/01_car_price_prediction.ipynb` — EDA, čišćenje, feature engineering, treniranje i evaluacija
- `src/` — modularne skripte za čišćenje, feature engineering, preprocessing, treniranje, evaluaciju i poređenje
- `models/car_price_model.joblib` — najbolji istrenirani pipeline
- `reports/model_comparison.csv` — metrike poređenja modela
- `requirements.txt` — zavisnosti

## Pokretanje
Preporučeno: Python 3.10+.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m src.model_comparison
```

Za notebook:
```bash
jupyter notebook
```
Otvorite `notebooks/01_car_price_prediction.ipynb` i pokrenite ćelije redom. Ako notebook pokrećete iz drugog direktorijuma, proverite relativnu putanju do `data/cars.csv`.

## Metodologija
Ciljna promenljiva je `priceUSD`. Podaci se čiste uklanjanjem nevalidnih ciljnih vrednosti, nemogućih godina i ekstremne kilometraže. Nevalidne zapremine motora postavljaju se na nedostajuću vrednost. Kategorijske vrednosti se normalizuju. Kreiraju se `car_age`, `mileage_per_year`, `engine_volume_liters`, `is_newer_car`, `is_high_mileage` i `brand_model`.

Numeričke karakteristike imputiraju se medijanom i skaliraju, a kategorijske imputiraju najčešćom vrednošću i kodiraju pomoću OneHotEncoder-a. Porede se Ridge Regression, Decision Tree Regressor i Random Forest Regressor uz isti train/test split (80/20, random_state=42). Za brže treniranje koristi se reproduktivan uzorak do 18.000 redova.

## Evaluacija
Prikazuju se MAE, MSE, RMSE i R². MAE i RMSE su izraženi u USD. Najbolji pipeline bira se po najmanjem MAE na test skupu.

## Napomena
Rezultati zavise od uzorka i kvaliteta podataka. Model je edukativni prototip, ne garantovana procena tržišne vrednosti. Za novu predikciju treba proslediti ulazne karakteristike u istom obliku kao originalne kolone, bez `priceUSD`.

## Rezultati treniranja (reprodukovani)

Na reproduktivnom uzorku od 18.000 redova (80/20 train/test split) dobijeni su sledeći rezultati:

| model            |   MAE_USD |         MSE |   RMSE_USD |       R2 |
|:-----------------|----------:|------------:|-----------:|---------:|
| Random Forest    |   1293.81 | 9.02016e+06 |    3003.36 | 0.84432  |
| Decision Tree    |   1543.4  | 1.32207e+07 |    3636.02 | 0.771824 |
| Ridge Regression |   2408.1  | 2.13997e+07 |    4625.98 | 0.630661 |

Random Forest je izabran kao najbolji model prema MAE. Rezultati mogu blago varirati u drugom okruženju zbog verzija biblioteka.
