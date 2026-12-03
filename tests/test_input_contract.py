import unittest

import numpy as np
import pandas as pd

from telco_churn.features import RAW_FEATURES, TelcoInput


def fixture():
    row = {name: "No" for name in RAW_FEATURES}
    row.update({
        "gender": "Female", "SeniorCitizen": 0, "tenure": 10,
        "MonthlyCharges": 50.0, "TotalCharges": "500.0",
        "InternetService": "DSL", "Contract": "Month-to-month",
        "PaymentMethod": "Electronic check",
    })
    return pd.DataFrame([row])


class InputContractTests(unittest.TestCase):
    def test_total_charges_blank_and_json_number(self):
        blank = fixture()
        blank["TotalCharges"] = " "
        normalized = TelcoInput().fit_transform(blank)
        self.assertTrue(np.isnan(normalized.loc[0, "TotalCharges"]))
        number = fixture()
        number["TotalCharges"] = 500.0
        pd.testing.assert_frame_equal(
            TelcoInput().fit_transform(fixture()), TelcoInput().fit_transform(number),
        )

    def test_reordered_columns_and_extra_id(self):
        raw = fixture()
        expected = TelcoInput().fit_transform(raw)
        raw = raw[raw.columns[::-1]].assign(customerID="example")
        pd.testing.assert_frame_equal(expected, TelcoInput().fit_transform(raw))

    def test_missing_required_column_fails(self):
        with self.assertRaisesRegex(ValueError, "Missing required"):
            TelcoInput().fit_transform(fixture().drop(columns="Contract"))


if __name__ == "__main__":
    unittest.main()

