#nettoyage des données data/raw to data/cleaned

from pathlib import Path
import pandas as pd

RawDataPath = Path("data/raw")
CleanedDataPath = Path("data/cleaned")

un_jour = 86400 #en secondes
invisible = "[\u200e\u200f]" #caractères invisibles

#netoyyage interactions
def clean_interactions(inter):
    #supprimer les doublons exacts
    inter = inter.copy() #sur une copy pour pas abimer 
    inter["t"]=inter["t"].astype(int)

    inter = inter.sort_values(["u", "i", "t"])
    inter["ecart_t"] = inter.groupby(["u", "i"])["t"].diff()
    inter = inter[~(inter["ecart_t"] < un_jour)]

    inter = inter.drop(columns=["ecart_t"])
    inter = inter.sort_values(["u", "t"]).reset_index(drop=True)
    return inter

def clean_subjects(texte):
    if  pd.isna(texte):
        return ""



def clean_items(items):
    items = items.copy()

    #titre enlever le " /" final
    items["Title"] = items["Title"].str.removesuffix(" /")

    #auteur enlever les chiffres, les espaces et les ponctuations en début et fin de chaine
    items["Author"] = items["Author"].str.split(r"\d",n=1).str[0]
    items["Author"] = items["Author"].str.strip(",(.-)")
    items["Author"] = items["Author"].str.removesuffix(", ca")
    items["Author"] = items["Author"].fillna("")

    return items

def main():
    brut = pd.read_csv(RawDataPath/"interactions.csv")
    propre = clean_interactions(brut)

    CleanedDataPath.mkdir(parents=True, exist_ok=True)
    propre.to_csv(CleanedDataPath/"interactions.csv", index=False)

    print(f"interactions.csv : {len(brut)} lignes -> {len(propre)} lignes")

    items_brut = pd.read_csv(RawDataPath/"items.csv")
    items_propre = clean_items(items_brut)
    items_propre.to_csv(CleanedDataPath/"items.csv", index=False)
    print(f"items.csv : {len(items_brut)} lignes -> {len(items_propre)} lignes")

if __name__ == "__main__":
    main()