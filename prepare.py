"""Step 2: one row per customer per purchase day from the retail-dbt project's tested tables.

    ./venv/bin/python prepare.py [path/to/retail.duckdb]      # default: ~/retail-dbt/retail.duckdb (run dbt build there first)

A purchase day's value is that customer's product sales minus anything they cancelled the same day; a day that nets
to zero or less (an order placed and cancelled within minutes) is not a purchase. Writes data/purchases.csv.gz
(customer, date, amount) and data/customers.csv (customer, country): anonymous IDs, no names.
"""
import os
import sys
from pathlib import Path

import duckdb

HERE = Path(__file__).parent
DB = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "retail-dbt" / "retail.duckdb"

SQL = """
with sales as (
    select customer_id as customer, cast(invoiced_at as date) as date, sum(revenue) as sales
    from fct_sales where customer_id is not null group by 1, 2
),
cancels as (
    select customer_id as customer, cast(invoiced_at as date) as date, -sum(line_amount) as cancelled
    from int_invoice_lines_classified where line_type = 'cancellation' and customer_id is not null group by 1, 2
)
select sales.customer, sales.date, round(sales.sales - coalesce(cancels.cancelled, 0), 2) as amount
from sales left join cancels using (customer, date)
where sales.sales - coalesce(cancels.cancelled, 0) > 0
order by 1, 2
"""


def main():
    (HERE / "data").mkdir(exist_ok=True)
    os.chdir(DB.parent)                     # dbt's views read the raw CSV by a path relative to the dbt project
    con = duckdb.connect(str(DB), read_only=True)
    p = con.execute(SQL).df()
    p.to_csv(HERE / "data" / "purchases.csv.gz", index=False)
    c = con.execute("select customer_id as customer, country from dim_customers order by 1").df()
    c.to_csv(HERE / "data" / "customers.csv", index=False)
    dropped = con.execute(f"select count(*) from (select customer_id, cast(invoiced_at as date) from fct_sales where customer_id is not null group by 1, 2)").fetchone()[0] - len(p)
    print(f"{len(p):,} purchase days from {p['customer'].nunique():,} customers ({p['date'].min()} to {p['date'].max()}); "
          f"{dropped} days dropped because the same-day cancellations cancelled them out")


if __name__ == "__main__":
    main()
