"""Order lookup and formatting service for fictional demonstration orders."""

import json
import re
from pathlib import Path
from typing import Any

ORDER_ID_PATTERN = re.compile(r"\b(NC\d{4})\b", re.IGNORECASE)


class OrderService:
    """Service to query and format fictional demonstration orders."""

    def __init__(self, orders_data_path: Path | str):
        self.orders_data_path = Path(orders_data_path)
        self.orders: dict[str, dict[str, Any]] = {}
        self.load_orders()

    def load_orders(self) -> None:
        """Load demonstration orders from JSON file."""
        if not self.orders_data_path.is_file():
            self.orders = {}
            return

        with open(self.orders_data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            order_list = data.get("orders", [])
            self.orders = {
                item["order_id"].upper(): item
                for item in order_list
                if "order_id" in item
            }

    @staticmethod
    def extract_order_id(text: str) -> str | None:
        """Extract order ID formatted like 'NC1001' from text."""
        if not text or not isinstance(text, str):
            return None
        match = ORDER_ID_PATTERN.search(text)
        if match:
            return match.group(1).upper()
        return None

    @staticmethod
    def is_valid_order_id_format(order_id: str) -> bool:
        """Check whether string strictly matches demo order ID format."""
        if not order_id or not isinstance(order_id, str):
            return False
        return bool(ORDER_ID_PATTERN.fullmatch(order_id.strip()))

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        """Lookup order by ID in demonstration dataset."""
        if not order_id:
            return None
        clean_id = order_id.strip().upper()
        return self.orders.get(clean_id)

    @staticmethod
    def format_order_summary(order: dict[str, Any]) -> str:
        """Format order details into a clean, honest demonstration summary."""
        items_summary = ", ".join(
            f"{i['name']} (x{i['qty']})" for i in order.get("items", [])
        )
        status = order.get("status", "Unknown")
        order_id = order.get("order_id", "")
        customer = order.get("customer_name", "Valued Customer")
        est_delivery = order.get("estimated_delivery")
        carrier = order.get("shipping_carrier", "SwiftPost (Demo)")
        tracking = order.get("tracking_number", "N/A")

        delivery_info = (
            f"• Estimated Delivery: {est_delivery}\n"
            if est_delivery
            else ""
        )
        if order.get("delivery_date"):
            delivery_info = f"• Delivered On: {order.get('delivery_date')}\n"

        return (
            f"📦 [Demonstration Order Record: {order_id}]\n"
            f"• Customer: {customer}\n"
            f"• Status: {status}\n"
            f"• Items: {items_summary}\n"
            f"• Total: ${order.get('total', 0.0):.2f}\n"
            f"{delivery_info}"
            f"• Carrier: {carrier}\n"
            f"• Tracking #: {tracking}\n\n"
            f"ℹ️ Note: This is simulated demonstration data from NovaCart. No real shipment exists."
        )
