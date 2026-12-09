import unittest

import pandas as pd

import app


class ReturnsRiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.customers, cls.products = app.load_reference_data()
        cls.training = app.deduplicate_training_data(app.load_orders(app.TRAIN_PATH))

    def test_features_exclude_post_return_fields_and_free_text(self):
        order = app.load_orders(app.TEST_PATH).head(1)
        features = app.make_features(order, self.customers, self.products)

        self.assertEqual(list(features.columns), app.FEATURE_COLUMNS)
        for excluded in (
            "pickup_scheduled_at",
            "last_service_event_type",
            "delivery_note",
            "customer_id",
            "source",
            "returned",
        ):
            self.assertNotIn(excluded, features.columns)

    def test_duplicate_order_reimports_are_collapsed_and_conflicts_rejected(self):
        raw = app.load_orders(app.TRAIN_PATH)
        deduplicated = app.deduplicate_training_data(raw)

        self.assertEqual(len(deduplicated), raw["order_id"].nunique())
        self.assertFalse(deduplicated["order_id"].duplicated().any())

        conflict = pd.concat([raw.iloc[[0]], raw.iloc[[0]]], ignore_index=True)
        conflict.loc[1, "returned"] = 1 - int(conflict.loc[0, "returned"])
        with self.assertRaisesRegex(ValueError, "conflicting returned labels"):
            app.deduplicate_training_data(conflict)

    def test_unknown_reference_records_return_score_and_visible_warning(self):
        model = app.fit_model(self.training, self.customers, self.products)
        service = app.ReturnsRiskService(model, self.customers, self.products)
        order = app.load_orders(app.TEST_PATH).iloc[0].to_dict()
        order["customer_id"] = "SYNTHETIC-CUSTOMER"

        result = service.predict(order)

        self.assertGreaterEqual(result["score"], 0)
        self.assertLessEqual(result["score"], 1)
        self.assertEqual(result["score_type"], "relative_risk_score")
        self.assertTrue(result["reasons"])
        self.assertTrue(any("Customer reference not found" in warning for warning in result["data_warnings"]))


if __name__ == "__main__":
    unittest.main()
