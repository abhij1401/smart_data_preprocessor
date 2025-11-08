import typer
import pandas as pd
from src.preprocess.missing_handler import handle_missing_values
from src.preprocess.outlier_detector import detect_outliers
from src.preprocess.encoder import encode_features
from src.preprocess.scaler import scale_features

app = typer.Typer(help="🤖 Smart Data Preprocessor — clean datasets for ML automatically!")

@app.command()
def preprocess(input_file: str, output_file: str = "cleaned_data.csv"):
    """
    Preprocess a dataset automatically and save the cleaned version.
    """
    typer.echo(f"📂 Loading dataset: {input_file}")
    df = pd.read_csv(input_file)

    typer.echo("🧹 Step 1: Handling missing values...")
    df = handle_missing_values(df)

    typer.echo("🚨 Step 2: Detecting & removing outliers...")
    df = detect_outliers(df)

    typer.echo("🔠 Step 3: Encoding categorical features...")
    df = encode_features(df)

    typer.echo("⚖️ Step 4: Scaling numerical features...")
    df = scale_features(df)

    df.to_csv(output_file, index=False)
    typer.echo(f"✅ Done! Cleaned data saved to {output_file}")

if __name__ == "__main__":
    app()
