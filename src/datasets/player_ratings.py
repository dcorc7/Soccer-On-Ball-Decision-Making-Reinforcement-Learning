import pandas as pd
from typing import Literal
import unicodedata
import re
from rapidfuzz import process, fuzz

SOCCER_NICKNAMES = {
    # English names
    "alex": "alexander",
    "andy": "andrew",
    "ben": "benjamin",
    "chris": "christopher",
    "dan": "daniel",
    "danny": "daniel",
    "dave": "david",
    "eddy": "edward",
    "ed": "edward",
    "frank": "francis",
    "fred": "frederico",
    "harry": "harold",
    "jack": "john",
    "jamie": "james",
    "joe": "joseph",
    "johnny": "john",
    "matt": "matthew",
    "mike": "michael",
    "nick": "nicholas",
    "pete": "peter",
    "rob": "robert",
    "bobby": "robert",
    "sam": "samuel",
    "steve": "steven",
    "tom": "thomas",
    "tony": "anthony",
    "will": "william",
    "billy": "william",
    # Spanish/Latin variants
    "pepe": "jose",
    "paco": "francisco",
    "curro": "francisco",
    "quique": "enrique",
    "isco": "francisco",
    "nacho": "ignacio",
    "juanjo": "juan jose",
    "juanma": "juan manuel",
    "juanpi": "juan pablo",
    "suso": "jesus",
    "cholo": "diego",
    "tito": "alfredo",
    "nando": "fernando",
    "fer": "fernando",
    "kiko": "francisco",
    "lucho": "luis",
    "lucho gonzalez": "luis gonzalez",
    "lalo": "eduardo",
    "lalo suarez": "luis suarez",
    # Portuguese/Brazilian diminutives
    "ronaldo": "ronaldo nazario",
    "ronaldinho": "ronaldo de assis moreira",
    "kaka": "ricardo kaka",
    "dani": "daniel",
    "neymar": "neymar junior",
    "ney": "neymar",
    "casemiro": "carlos henrique casimiro",
    "marquinhos": "marcos aoas correa",
    "tite": "adenor bacchi",
    "gabigol": "gabriel barbosa",
    "gabriel jesus": "gabriel fernando jesus",
    "vinicius": "vinicius junior",
    "vini": "vinicius junior",
    "raphinha": "raphael dias belloli",
    "richarlison": "richarlison de andrade",
    "rodrygo": "rodrygo goes",
    "bruno g": "bruno guimaraes",
    "gabi": "gabriel",
    "pedrinho": "pedro",
    "ederson": "ederson santana de moraes",
    "alisson": "alisson becker",
    "thiago silva": "thiago emiliano da silva",
    # African & Arabic short forms
    "mo": "mohamed",
    "momo": "mohamed",
    "salah": "mohamed salah",
    "mane": "sadio mane",
    "riyad": "riyad mahrez",
    "mahrez": "riyad mahrez",
    "koulibaly": "kalidou koulibaly",
    "hakimi": "achraf hakimi",
    "zizo": "ahmed sayed",
    "taha": "mohamed taha",
    "oussama": "oussama idrissi",
    "youssef": "youssef en-nesyri",
    "enzo": "enzo fernandez",
    "nico": "nicolas",
    "leo": "lionel",
    "messi": "lionel messi",
    "cr7": "cristiano ronaldo",
    "ronaldo": "cristiano ronaldo",
    # Italian nicknames
    "gigi": "luigi",
    "pippo": "filippo",
    "beppe": "giuseppe",
    "peppe": "giuseppe",
    "toto": "antonio",
    "nino": "giovanni",
    "carlo": "carlos",
    "gio": "giovanni",
    # French diminutives
    "flo": "florian",
    "momo": "mohamed",
    "seb": "sebastien",
    "math": "mathieu",
    "benji": "benjamin",
    "anto": "antoine",
    "alexandre": "alex",
    "lucas": "luc",
}


class PlayerRatingBuilder:
    def __init__(
        self,
        soccer_nicknames: dict = SOCCER_NICKNAMES,
        save_path: str = "data/raw_data/player_ratings_merged.csv",
    ):
        self.nicknames = soccer_nicknames
        self.save_path = save_path

    def build(self) -> None:
        """Create the player ratings dataset"""
        self.load_and_preprocess_data()
        self.process_names()
        self.merge_datasets()
        self.apply_player_metrics()
        self.save_data()

    def load_and_preprocess_data(self) -> None:
        # Load and preprocess FIFA data
        self.fifa = pd.read_csv("data/raw_data/fifa_25_data.csv")
        self.fifa_24 = pd.read_csv("data/raw_data/fifa_24_data.csv")[['Name', 'URL', 'Overall', 'Shooting', 'Passing', "Dribbling", 'Defending', 'Physicality', 'Interceptions', 'GK']]
        self.fifa_24['player_id'] = self.fifa_24['URL'].str.extract(r'(\d+)/?$')[0].astype(int)
        self.fifa_24 = self.fifa_24.astype({'Overall': float, 'Shooting': float, 'Passing': float, 'Dribbling': float, 'Defending': float, 'Physicality': float, 'Interceptions': float, 'GK': float})

        self.fifa["dob"] = pd.to_datetime(
            self.fifa["dob"], errors="coerce", infer_datetime_format=True
        )
        self.fifa["full_name"] = self.fifa["full_name"].astype(str)
        self.fifa = self.fifa.drop_duplicates(subset="full_name")

        # Load and preprocess Impect EPL player season data
        self.epl = pd.read_csv("data/raw_data/epl_impect_player_seasons.csv")
        self.epl["birth_date"] = pd.to_datetime(
            self.epl["birth_date"], errors="coerce", infer_datetime_format=True
        )
        self.epl = self.epl.drop_duplicates(subset="common_name")

    def process_names(self):
        # Remove accents
        self.fifa["full_name"] = self.fifa["full_name"].apply(self._remove_accents)
        self.epl["common_name"] = self.epl["common_name"].apply(self._remove_accents)

        # Normalize nicknames
        self.fifa["full_name"] = self.fifa["full_name"].apply(self._normalize_nicknames)
        self.epl["common_name"] = self.epl["common_name"].apply(
            self._normalize_nicknames
        )

        # Fuzzy match names with bday verification from epl data
        self.fifa = self._fuzzy_match_names_with_birthday(
            self.fifa, self.epl, threshold=75
        )

        # Remove middle names from both datasets
        self.fifa["full_name"] = self.fifa["full_name"].apply(self._remove_middle_name)
        self.epl["common_name"] = self.epl["common_name"].apply(
            self._remove_middle_name
        )

    def merge_datasets(self):
        self.fifa = self.fifa.merge(
            self.epl, left_on="full_name", right_on="common_name", how="inner"
        )
    
    def apply_player_metrics(self):
        self.fifa = self.fifa.merge(
            self.fifa_24, left_on="player_id", right_on="player_id", how="left"
        )

    def save_data(self):
        self.fifa.to_csv(self.save_path, index=False)

    ##### Helper Functions #####

    def _remove_accents(self, name):
        """Helper function to remove accents from a name for matching"""
        name = name.lower()
        name = name.strip()
        name = re.sub(r"[^\w\s]", "", name)
        name = name.encode("ascii", errors="ignore").decode()
        return "".join(
            c
            for c in unicodedata.normalize("NFKD", name)
            if not unicodedata.combining(c)
        )

    def _normalize_nicknames(self, name):
        """Helper function to convert common soccer nicknames to standard values"""
        n = name.lower()
        for short, full in self.nicknames.items():
            if n == short or n.startswith(short + " "):
                return n.replace(short, full, 1)
        return n

    def _fuzzy_match_names_with_birthday(
        self,
        df1,
        df2,
        threshold=75,
        df1_name_col="full_name",
        df2_name_col="common_name",
        df1_bday_col="dob",
        df2_bday_col="birth_date",
    ):
        """
        Fuzzy match names from df1 to df2 using a threshold and only if birthdays match.
        Returns df1 with a standardized name column.
        """
        # Ensure birthdays are datetime
        df1[df1_bday_col] = pd.to_datetime(df1[df1_bday_col], errors="coerce")
        df2[df2_bday_col] = pd.to_datetime(df2[df2_bday_col], errors="coerce")

        name_map = {}

        for idx1, row in df1.iterrows():
            name1 = row[df1_name_col]
            bday1 = row[df1_bday_col]

            # Filter df2 to only same birthday
            if pd.notna(bday1):
                df2_filtered = df2[df2[df2_bday_col] == bday1]
            else:
                df2_filtered = df2  # fallback to all if birthday missing

            if df2_filtered.empty:
                name_map[name1] = None
                continue

            # Use extractOne without return_index
            result = process.extractOne(
                name1,
                df2_filtered[df2_name_col].tolist(),
                scorer=fuzz.token_sort_ratio,
                score_cutoff=threshold,
            )

            if result:
                match_name, score, _ = result  # RapidFuzz no longer returns index
                name_map[name1] = match_name
            else:
                name_map[name1] = None

        # Map back to df1
        df1["matched_name"] = df1[df1_name_col].map(name_map)
        df1["full_name"] = df1.apply(
            lambda row: row["matched_name"]
            if row["matched_name"]
            else row[df1_name_col],
            axis=1,
        )
        df1 = df1.drop(columns=["matched_name"])

        return df1

    def _remove_middle_name(self, full_name):
        parts = full_name.split()

        if len(parts) <= 2:
            return full_name  # No middle name to process

        # Start with first name
        new_parts = [parts[0]]
        i = 1
        while i < len(parts) - 1:  # Skip last part for now
            if len(parts[i]) <= 2:
                # Merge short middle name with next part
                merged = parts[i] + parts[i + 1]
                new_parts.append(merged)
                i += 2
            else:
                # Skip middle name
                i += 1

        # Always append last name
        new_parts.append(parts[-1])

        return f"{new_parts[0]} {new_parts[-1]}"
