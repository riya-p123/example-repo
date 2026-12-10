from importlib.resources import files
from pathlib import Path
from scipy.stats import chi2_contingency
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np 


def load() -> pd.DataFrame:
    """Load the survey dataset as a DataFrame."""
    # __init__.py -> example_repo -> src -> example-repo
    root_dir = Path(__file__).resolve().parent.parent.parent
    path = root_dir/ "data" / "Fashion_Retail_Sales.csv"
    with path.open("rb") as f:
        return pd.read_csv(f)

def bar_graph(df: pd.DataFrame) -> None:
    """Graph the dataset."""
    print("\n=== Data Summary ===")
    print(df.info())
    #check sum on null values in each column
    print(f"Sum null values: {df.isnull().sum()}")
    #visualizations
    # select_dtypes() method is used to select columns of a specific data type from the DataFrame. In this case, it selects columns with data types "object" and "category", which are typically used for text data. The resulting columns are stored in the variable text_columns.
    text_columns = df.select_dtypes(include=["object","category"]).columns
    print(f"Data types:\n{df.dtypes}")
    if (len(text_columns) > 0):
        target_column = text_columns[0]
        value_counts = df[target_column].value_counts()
        #chart figure layout
        fig = plt.figure(figsize=(10,10))
        ax = fig.add_subplot()
        # This line is to create a horizontal bar chart using the value counts of the target column
        ax.barh(value_counts.index, value_counts.values, color="purple", edgecolor="black")
        # .plot(kind="bar", color="purple", edgecolor="black")
        plt.title(f"Distribution of Items by '{target_column}'")
        # This line is to set the x-axis label to the name of the target column instead of the default label
        plt.xlabel(target_column)
        # This line is to set the y-axis label to "Count" instead of the default label
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()
        print(f"\nBar chart distribution of '{target_column}'")
    else:
        print("No columns found for visualization.")

def payment_chart(df: pd.DataFrame) -> pd.DataFrame:
    """Plot Payment Percentages by Item Purchased"""
    # pd.crosstab() calculates the percentage of each payment method for each item purchased.
    # Two dataframes: df["Item Purchased"] and df["Payment Method"] are the two columns used to create the crosstab.
    print(f"\nPayment Percentages by Item Purchased:")
    payment_percentages = pd.crosstab(
        df["Item Purchased"],
        df["Payment Method"],
        normalize="index"
    ) * 100
    # payment_percentages.round(1) rounds the percentages to one decimal place for better readability.
    print(payment_percentages.round(1))
    return payment_percentages
    
def payment_percentages_plot(payment_percentages:pd.DataFrame) -> None:
    # payment_percentages.plot() creates a bar chart to visualize the payment percentages by item purchased 
    # payment_percentages is the pandas dataframe created earlier
    ax = payment_percentages.plot(
        kind="bar",
        # stacked=True puts the payment methods on top of each other in the bar chart, making it easier to compare the total percentages for each item purchased.
        stacked=True,
        figsize=(10, 6)
    )

    ax.set_title("Payment Percentages by Item Purchased")
    ax.set_xlabel("Item Purchased")
    ax.set_ylabel("Percentage of purchases")
    # set_ylim(0, 100) sets the y-axis limits to be between 0 and 100, which is reasonable for the given dataset
    ax.set_ylim(0, 100)

    # Rotate the x-axis labels for better readability
    plt.xticks(rotation=45, ha="right")
    # Add a legend to the chart to indicate which color corresponds to which payment method
    plt.legend(title="Payment Method")
    # tight_layout() adjusts the layout of the chart to make sure that all elements fit within the figure area and are not cut off.
    plt.tight_layout()
    plt.show()

def payment_chi_squared(df: pd.DataFrame) -> None:
    """Perform Chi-Squared Test for Independence on Payment Method and Item Purchased"""
    # data is a new DataFrame that contains only the "Payment Method" and "Item Purchased" columns from the original DataFrame df, with any rows containing missing values dropped.
    data = df[["Payment Method", "Item Purchased"]].dropna()
    print(f"Rows excluded for missing values: {len(df) -len(data)}")
    # pd.crosstab() creates a contingency table (cross-tabulation) of the counts of occurrences for each combination of "Item Purchased" and "Payment Method". The resulting table is stored in the variable counts.
    counts = pd.crosstab(data["Item Purchased"], data["Payment Method"])
    # Perform the Chi-Squared test
    # chi2_contingency() function from the scipy.stats module is used to perform the Chi-Squared test for independence on the contingency table counts. 
    # It returns four values: chi2 (the Chi-Squared statistic), p_value (the p-value of the test), dof (degrees of freedom), and expected (the expected frequencies if the null hypothesis is true).
    chi2, p_value, dof, expected = chi2_contingency(counts)
    print(f"Chi-Squared Statistic: {chi2}")
    print(f"P-Value: {p_value}")
    print(f"Degrees of Freedom: {dof}")
    # Create a DataFrame for the expected frequencies with the same index and columns as the counts DataFrame
    expected_table = pd.DataFrame(expected, index=counts.index, columns=counts.columns)
    print("\nExpected counts if the variables were independent:")
    # expected_table.round(2) rounds the expected counts to two decimal places for better readability.
    print(expected_table.round(2))
    # Check for expected counts below 5
    print(f"\nCells with expected counts below 5: {(expected_table < 5).sum()}")

def synthetic_clothing_accessories(p_accessories, p_clothing, noise=0, seed=40):
    # creates random number generator 
    # seed controls its starting state 
    rng = np.random.default_rng(seed)

    # Make 300 purchases for each group: 600 purchases total
    # groups contains 600 values, a one dimensional array of length 600
    groups = np.repeat(["Accessories", "Clothing"], 300)

    # Give each purchase its group's card probability stated in the parameter
    # probabilities is a one dimensional array of length 600
    probabilities = np.repeat([p_accessories, p_clothing], 300)

    # Generate payment decisions: True = card, False = cash
    # length of groups is 600
    # rng.random(len(groups)) generates 600 random decimals between 0 and 1 except 1
    # is_card is a 1d array of length 600, true means card and false means cash
    # is_card is a boolean array where each element is True if the corresponding random number is less than the corresponding probability, and False otherwise
    is_card = rng.random(len(groups)) < probabilities

    # Independently decide which payments to reverse
    flip_payment = rng.random(len(groups)) < noise

    # Reverse the selected payments
    is_card[flip_payment] = ~is_card[flip_payment]

    # Create a DataFrame with the generated data
    # np.where(condition, x, y) returns an array with elements from x where the condition is True, and elements from y where the condition is False. In this case, it returns "Credit Card" where is_card is True, and "Cash" where is_card is False.
    return pd.DataFrame({
        "Group": groups,
        "Payment Method": np.where(is_card, "Credit Card", "Cash")
    })
  


# def make_synthetic_data(card_probabilities, n_per_item=100, seed=42):
#     """Generate purchases using a card probability for each category."""
#     # Create a random number generator with a fixed seed for reproducibility.
#     rng = np.random.default_rng(seed)
#     # Define the item categories and their corresponding card probabilities.
#     categories = np.array([
#         "Handbag", "T-shirt", "Trousers",
#         "Shoes", "Coat", "Hat"
#     ])
#     # Create 100 purchase records for each item category.
#     items = np.repeat(categories, n_per_item)
#     # Give each purchase its category's card probability.
#     probabilities = np.repeat(card_probabilities, n_per_item)
#     # Generate and store one random number per purchase.
#     random_numbers = rng.random(len(items))
#     # A number below the card probability produces a card payment.
#     payments = np.where(
#         random_numbers < probabilities,
#         "Credit Card",
#         "Cash"
#     )
#     # Create a DataFrame with the generated data.
#     return pd.DataFrame({
#         "Item Purchased": items,
#         "Card Probability": probabilities,
#         "Random Number": random_numbers,
#         "Payment Method": payments
#     })

# def plot_synthetic_data(data, title):
#     """Compare the generating probabilities with observed percentages."""
#     # Calculate the expected card payment percentages for each item category based on the generating probabilities.
#     expected = (
#         data.groupby("Item Purchased")["Card Probability"].first() * 100
#     )
#     # Calculate the observed card payment percentages for each item category based on the simulated data.
#     observed = (
#         data.assign(is_card=data["Payment Method"] == "Credit Card")
#         .groupby("Item Purchased")["is_card"].mean() * 100
#     )
#     # Create a DataFrame to compare the expected and observed percentages.
#     comparison = pd.DataFrame({
#         "Generating rule": expected,
#         "Simulated sample": observed
#     })
#     # Create a bar plot to visualize the comparison between the generating probabilities and observed percentages.
#     ax = comparison.plot.bar(figsize=(9, 5))
#     ax.set_title(title)
#     ax.set_ylabel("Card payments (%)")
#     ax.set_xlabel("Item category")
#     ax.set_ylim(0, 100)

#     plt.xticks(rotation=45, ha="right")
#     plt.tight_layout()
#     plt.show()

def main() -> None:
    df = load()
    #print(f"{len(df)} rows, {len(df.columns)} columns")
    #print(df.head())
    #bar_graph(df)
    #payment_chart(df)
    #percentages = payment_chart(df)
    #payment_percentages_plot(percentages)
    equal_data = make_synthetic_data([0.5] * 6)
    plot_synthetic_data(equal_data, "50/50 rule in every category")
    unequal_data = make_synthetic_data([0.6] * 6)
    plot_synthetic_data(unequal_data, "60% card rule in every category")
    associated_data = make_synthetic_data(
    [0.4, 0.4, 0.4, 0.8, 0.8, 0.8]
    )
    plot_synthetic_data(associated_data, "Card probability varies by category")
    #payment_chi_squared(df)
