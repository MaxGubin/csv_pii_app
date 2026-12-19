//! The PII entity labels the GLiNER2 PII model was trained on, grouped for the UI.

/// A named group of related entity labels.
pub struct LabelGroup {
    pub name: &'static str,
    pub labels: &'static [&'static str],
}

/// All 42 labels of `fastino/gliner2-privacy-filter-PII-multi`, grouped by theme.
pub const LABEL_GROUPS: &[LabelGroup] = &[
    LabelGroup {
        name: "Identity",
        labels: &[
            "person",
            "full_name",
            "first_name",
            "middle_name",
            "last_name",
            "date_of_birth",
            "username",
        ],
    },
    LabelGroup {
        name: "Contact",
        labels: &["email", "phone_number"],
    },
    LabelGroup {
        name: "Location & network",
        labels: &[
            "address",
            "street_address",
            "city",
            "state_or_region",
            "postal_code",
            "country",
            "ip_address",
        ],
    },
    LabelGroup {
        name: "Government IDs",
        labels: &[
            "government_id",
            "national_id_number",
            "passport_number",
            "drivers_license_number",
            "license_number",
            "tax_id",
            "tax_number",
        ],
    },
    LabelGroup {
        name: "Financial",
        labels: &[
            "bank_account",
            "account_number",
            "routing_number",
            "iban",
            "payment_card",
            "card_number",
            "card_expiry",
            "card_cvv",
        ],
    },
    LabelGroup {
        name: "Accounts & secrets",
        labels: &[
            "account_id",
            "sensitive_account_id",
            "password",
            "secret",
            "api_key",
            "access_token",
            "recovery_code",
        ],
    },
    LabelGroup {
        name: "Dates",
        labels: &[
            "sensitive_date",
            "document_date",
            "expiration_date",
            "transaction_date",
        ],
    },
];

/// Labels that are off by default: on their own they rarely identify a person, and turning them
/// on flags columns such as "country" or "order date" in most business data.
pub const DEFAULT_OFF: &[&str] = &["country", "document_date", "transaction_date"];

/// Every label in display order.
pub fn all_labels() -> Vec<&'static str> {
    LABEL_GROUPS.iter().flat_map(|g| g.labels.iter().copied()).collect()
}

/// Human-friendly form of a label: `phone_number` -> `Phone number`.
pub fn pretty(label: &str) -> String {
    let s = label.replace('_', " ");
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

/// Guesses a label from a column header, used when the model is unavailable and as a hint.
/// Matches whole words of the normalized header to avoid hits such as "ip" in "shipping".
pub fn header_hint(header: &str) -> Option<&'static str> {
    let norm: String = header
        .chars()
        .map(|c| if c.is_alphanumeric() { c.to_ascii_lowercase() } else { ' ' })
        .collect();
    let words: Vec<&str> = norm.split_whitespace().collect();
    let joined = words.join("");
    let has = |w: &str| words.contains(&w);
    let contains = |s: &str| joined.contains(s);

    if contains("email") || has("mail") {
        return Some("email");
    }
    if contains("phone") || has("tel") || contains("mobile") || has("fax") || has("cell") {
        return Some("phone_number");
    }
    if has("ssn") || contains("socialsecurity") || contains("nationalid") {
        return Some("national_id_number");
    }
    if contains("passport") {
        return Some("passport_number");
    }
    if contains("license") || contains("licence") {
        return Some("license_number");
    }
    if contains("tax") || has("tin") || has("vat") {
        return Some("tax_id");
    }
    if contains("iban") {
        return Some("iban");
    }
    if contains("creditcard") || contains("cardnumber") || has("cc") || has("pan") {
        return Some("card_number");
    }
    if has("cvv") || has("cvc") {
        return Some("card_cvv");
    }
    if contains("account") || contains("bank") || contains("routing") {
        return Some("account_number");
    }
    if contains("password") || has("pwd") || has("pass") {
        return Some("password");
    }
    if contains("secret") || contains("token") || contains("apikey") {
        return Some("secret");
    }
    if contains("birth") || has("dob") {
        return Some("date_of_birth");
    }
    if has("ip") || contains("ipaddress") || has("ipv4") || has("ipv6") {
        return Some("ip_address");
    }
    if contains("username") || has("login") || has("user") || contains("handle") {
        return Some("username");
    }
    if contains("name") || contains("surname") {
        return Some("full_name");
    }
    if contains("address") || contains("street") {
        return Some("street_address");
    }
    if has("zip") || contains("postal") || contains("postcode") {
        return Some("postal_code");
    }
    if has("city") || has("town") {
        return Some("city");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn has_all_42_labels_once() {
        let mut l = all_labels();
        assert_eq!(l.len(), 42);
        l.sort();
        l.dedup();
        assert_eq!(l.len(), 42);
        for d in DEFAULT_OFF {
            assert!(l.contains(d));
        }
    }

    #[test]
    fn header_hints() {
        assert_eq!(header_hint("Email Address"), Some("email"));
        assert_eq!(header_hint("full_name"), Some("full_name"));
        assert_eq!(header_hint("ip_address"), Some("ip_address"));
        assert_eq!(header_hint("shipping_method"), None);
        assert_eq!(header_hint("quantity"), None);
        assert_eq!(header_hint("SSN"), Some("national_id_number"));
        assert_eq!(header_hint("credit_card"), Some("card_number"));
        assert_eq!(header_hint("country"), None);
    }

    #[test]
    fn pretty_labels() {
        assert_eq!(pretty("phone_number"), "Phone number");
        assert_eq!(pretty("iban"), "Iban");
    }
}
