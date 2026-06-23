import pandas as pd


def build_comparison_dataframe(result):

    data = {
        "Tokenizer": [],
        "Token Count": [],
        "Average Length": [],
        "Max Length": [],
        "Min Length": [],
        "Speed (ms)": []
    }

    for tokenizer_name, tokenizer_data in result.items():

        metrics = tokenizer_data["metrics"]

        data["Tokenizer"].append(
            tokenizer_name.upper()
        )

        data["Token Count"].append(
            metrics["token_count"]
        )

        data["Average Length"].append(
            metrics["avg_length"]
        )

        data["Max Length"].append(
            metrics["max_length"]
        )

        data["Min Length"].append(
            metrics["min_length"]
        )

        data["Speed (ms)"].append(
            metrics["speed_ms"]
        )

    return pd.DataFrame(data)
