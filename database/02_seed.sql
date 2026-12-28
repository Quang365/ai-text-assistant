SELECT setseed(0.42);

-- 1. Branches

INSERT INTO branches (branch_name, city)
VALUES
    ('Quan 1', 'Ho Chi Minh City'),
    ('Quan 3', 'Ho Chi Minh City'),
    ('Thu Duc', 'Ho Chi Minh City'),
    ('Tan Binh', 'Ho Chi Minh City'),
    ('Binh Thanh', 'Ho Chi Minh City'),
    ('Hoan Kiem', 'Ha Noi'),
    ('Cau Giay', 'Ha Noi'),
    ('Hai Chau', 'Da Nang'),
    ('Ninh Kieu', 'Can Tho'),
    ('Hong Bang', 'Hai Phong');


-- 2. Customers

INSERT INTO customers (
    registered_branch_id,
    full_name,
    customer_type,
    registration_date
)
SELECT
    1 + FLOOR(random() * 10)::INT,
    CASE
        WHEN i % 10 = 0 THEN 'Company ' || i
        ELSE 'Customer ' || i
    END,
    CASE
        WHEN i % 10 = 0 THEN 'CORPORATE'
        ELSE 'INDIVIDUAL'
    END,
    DATE '2020-01-01' + FLOOR(random() * 1826)::INT
FROM generate_series(1, 1000) AS i;


-- 3. Account types

INSERT INTO account_types (type_name)
VALUES
    ('Current Account'),
    ('Savings Account'),
    ('Term Deposit'),
    ('Business Account');


-- 4. Accounts

INSERT INTO accounts (
    customer_id,
    branch_id,
    account_type_id,
    balance,
    status
)
SELECT
    1 + (i - 1) % 1000,
    1 + FLOOR(random() * 10)::INT,
    CASE
        WHEN i % 10 = 0 THEN 4
        ELSE 1 + FLOOR(random() * 3)::INT
    END,
    ROUND((random() * 500000000)::NUMERIC, 2),
    CASE
        WHEN i % 20 = 0 THEN 'CLOSED'
        WHEN i % 10 = 1 THEN 'INACTIVE'
        ELSE 'ACTIVE'
    END
FROM generate_series(1, 2000) AS i;

UPDATE accounts
SET balance = 0
WHERE status = 'CLOSED';


-- 5. Transaction types

INSERT INTO transaction_types (type_name)
VALUES
    ('Transfer'),
    ('Deposit'),
    ('Withdrawal'),
    ('Bill Payment'),
    ('Interest Payment');


-- 6. Transactions

INSERT INTO transactions (
    account_id,
    transaction_type_id,
    amount,
    direction,
    transaction_date
)
SELECT
    1 + FLOOR(random() * 2000)::INT,
    1 + (i - 1) % 5,
    ROUND((10000 + random() * 50000000)::NUMERIC, 2),
    CASE
        WHEN (i - 1) % 5 IN (1, 4) THEN 'CREDIT'
        WHEN (i - 1) % 5 IN (2, 3) THEN 'DEBIT'
        WHEN random() < 0.5 THEN 'DEBIT'
        ELSE 'CREDIT'
    END,
    TIMESTAMP '2025-01-01'
        + random() * INTERVAL '365 days'
FROM generate_series(1, 50000) AS i;


-- 7. Cards

INSERT INTO cards (
    account_id,
    card_type,
    status
)
SELECT
    1 + FLOOR(random() * 2000)::INT,
    CASE
        WHEN i % 3 = 0 THEN 'CREDIT'
        ELSE 'DEBIT'
    END,
    CASE
        WHEN i % 20 = 0 THEN 'BLOCKED'
        WHEN i % 15 = 0 THEN 'EXPIRED'
        ELSE 'ACTIVE'
    END
FROM generate_series(1, 1500) AS i;

UPDATE cards
SET status = 'BLOCKED'
WHERE account_id IN (
    SELECT account_id
    FROM accounts
    WHERE status = 'CLOSED'
);


-- 8. Loan products

INSERT INTO loan_products (product_name)
VALUES
    ('Personal Loan'),
    ('Home Loan'),
    ('Auto Loan'),
    ('Business Loan');


-- 9. Loans

INSERT INTO loans (
    customer_id,
    branch_id,
    loan_product_id,
    principal_amount,
    outstanding_balance,
    interest_rate,
    status
)
SELECT
    1 + FLOOR(random() * 1000)::INT,
    1 + FLOOR(random() * 10)::INT,
    1 + FLOOR(random() * 4)::INT,
    50000000 + FLOOR(random() * 2000000000),
    0,
    ROUND((5 + random() * 10)::NUMERIC, 2),
    CASE
        WHEN i % 10 = 0 THEN 'PAID'
        WHEN i % 7 = 0 THEN 'OVERDUE'
        ELSE 'ACTIVE'
    END
FROM generate_series(1, 500) AS i;


-- 10. Loan payments
-- Simplified: all payments reduce principal.

INSERT INTO loan_payments (
    loan_id,
    amount,
    payment_date
)
SELECT
    l.loan_id,
    CASE
        WHEN l.status = 'PAID'
            THEN l.principal_amount / 10
        ELSE ROUND(l.principal_amount / 20, 2)
    END,
    DATE '2025-01-01' + (i * 30)
FROM loans l
CROSS JOIN generate_series(1, 10) AS i;

UPDATE loans l
SET outstanding_balance = l.principal_amount - p.total_paid
FROM (
    SELECT loan_id, SUM(amount) AS total_paid
    FROM loan_payments
    GROUP BY loan_id
) p
WHERE l.loan_id = p.loan_id;


-- 11. Departments

INSERT INTO departments (department_name)
VALUES
    ('Customer Service'),
    ('Credit'),
    ('Risk Management'),
    ('Operations'),
    ('Information Technology');


-- 12. Employees

INSERT INTO employees (
    branch_id,
    department_id,
    full_name,
    job_title
)
SELECT
    1 + (i - 1) % 10,
    1 + FLOOR(random() * 5)::INT,
    'Employee ' || i,
    CASE
        WHEN i % 10 = 0 THEN 'Manager'
        WHEN i % 3 = 0 THEN 'Senior Officer'
        ELSE 'Officer'
    END
FROM generate_series(1, 100) AS i;