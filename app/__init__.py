class LoanDefaultPredictor:
    def __init__(self):
        self.model = None
        self.model_path = "app/models/saved/loan_default_model_inr.pkl"
        self.usd_to_inr_rate = self.fetch_usd_to_inr_rate()  # dynamically set

    def fetch_usd_to_inr_rate(self):
        """Fetch the latest USD to INR conversion rate from a public API."""
        try:
            response = requests.get("https://api.exchangerate-api.com/v4/latest/USD")
            data = response.json()
            return float(data['rates']['INR'])
        except Exception as e:
            print(f"Error fetching exchange rate: {e}")
            return 83.5  # fallback rate
