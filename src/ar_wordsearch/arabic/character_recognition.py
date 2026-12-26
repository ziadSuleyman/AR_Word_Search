class CharacterRecognizer:
    def __init__(self, character_rules):
        if not character_rules:
            raise ValueError("Character rules cannot be empty.")

        self.character_rules = character_rules

    def recognize(self, body_group, dot_features):
        dot_count = dot_features["dot_count"]
        above_count = dot_features["above_count"]
        below_count = dot_features["below_count"]

        rule_key = (
            int(body_group),
            int(dot_count),
            int(above_count),
            int(below_count)
        )

        return self.character_rules.get(rule_key)