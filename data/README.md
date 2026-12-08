# Data

`raw/walmart_weekly_45stores.csv` is the "Walmart Dataset" from Kaggle
(https://www.kaggle.com/datasets/yasserh/walmart-dataset). It is a
store-level roll-up of the
[Walmart Recruiting - Store Sales Forecasting](https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting)
competition data: 45 stores, 143 weeks from 2010-02-05 to 2012-10-26,
6435 rows, no missing values.

| column | meaning |
|---|---|
| Store | store number, 1-45 |
| Date | week ending date (a Friday), stored as dd-mm-yyyy |
| Weekly_Sales | sales for the store that week, USD |
| Holiday_Flag | 1 if the week contains one of the four holidays below |
| Temperature | average temperature in the region, F |
| Fuel_Price | regional fuel price, USD/gallon |
| CPI | consumer price index |
| Unemployment | regional unemployment rate, % |

Holiday weeks flagged in the file:

- Super Bowl: 12 Feb 2010, 11 Feb 2011, 10 Feb 2012
- Labor Day: 10 Sep 2010, 9 Sep 2011, 7 Sep 2012
- Thanksgiving: 26 Nov 2010, 25 Nov 2011
- Christmas: 31 Dec 2010, 30 Dec 2011

Note that the Christmas flag sits on the week *after* the big sales peak.
The peak is the week ending just before Christmas Day, which has no flag.
The flag is still given to the models, but most of the holiday signal
comes from sales in the same week last year and the weeks either side of it.

The file is kept in the repo because it is small (300 KB) and the
experiments should run without a Kaggle login.
