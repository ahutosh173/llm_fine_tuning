from inference import generate_sql, load_finetuned_model


TEST_PROMPTS = [
    "Generate SQL to count all successful UPI transactions.",
    "Generate SQL to count all failed UPI transactions.",
    "Find the average amount of successful transactions.",
    "Find the maximum transaction amount.",
    "Find the minimum transaction amount.",
    "Calculate the total amount transferred.",
    "Find total transactions grouped by transaction status.",
    "Find total amount grouped by payer bank.",
    "Find transaction count grouped by payee bank.",
    "List the top 10 highest transaction amounts.",
    "List the top 5 payers based on total amount sent.",
    "List the top 10 payees receiving the highest amount.",
    "Find all transactions performed today.",
    "Find all transactions in the last seven days.",
    "Count transactions for each day.",
    "Find transactions whose amount is greater than 10000.",
    "Find successful PAY transactions.",
    "Find failed COLLECT transactions.",
    "Find the payer who has made the highest number of successful transactions.",
    "Find payees that received more than 100 transactions.",
    "Generate SQL to detect suspicious accounts receiving transactions from many unique payers.",
    "Find accounts with unusually high incoming transaction count.",
    "Find accounts with many failed transactions.",
    "Generate SQL to find dormant accounts becoming suddenly active.",
    "Generate SQL to find accounts receiving money from many unique devices.",
]


def run_evaluation():
    model, tokenizer = load_finetuned_model()

    for i, prompt in enumerate(TEST_PROMPTS, 1):
        print("=" * 100)
        print(f"TEST {i}")
        print(f"PROMPT: {prompt}")

        sql = generate_sql(prompt, model, tokenizer)

        print("\nMODEL OUTPUT:")
        print(sql)
        print()


if __name__ == "__main__":
    run_evaluation()
