cac40_tickers = {
 "AIR.PA": "Airbus",
    "AI.PA": "Air Liquide",
    "ALO.PA": "Alstom",
    "MT.AS": "ArcelorMittal",
    "CS.PA": "AXA",
    "BNP.PA": "BNP Paribas",
    "CAP.PA": "Capgemini",
    "CA.PA": "Carrefour",
    "ACA.PA": "Crédit Agricole",
    "DG.PA": "Vinci",
    "ENGI.PA": "Engie",
    "EL.PA": "EssilorLuxottica",
    "RMS.PA": "Hermès",
    "KER.PA": "Kering",
    "OR.PA": "L'Oréal",
    "MC.PA": "LVMH",
    "ML.PA": "Michelin",
    "ORA.PA": "Orange",
    "PUB.PA": "Publicis",
    "RI.PA": "Pernod Ricard",
    "GLE.PA": "Société Générale",
    "SU.PA": "Schneider Electric",
    "SAN.PA": "Sanofi",
    "STLA.MI": "Stellantis",   # works better on Yahoo than STLA.PA
    "STM.PA": "STMicroelectronics",
    "TEC.PA": "Technip Energies",
    "HO.PA": "Thales",
    "URW.AS": "Unibail-Rodamco-Westfield",  # Amsterdam listing
    "WLN.PA": "Worldline",
    "AI.PA": "Air Liquide",
    "BN.PA": "Danone",
    "LR.PA": "Legrand",
    "DG.PA": "Vinci",
    "UL.PA": "Unilever",
    "SGO.PA": "Saint-Gobain",
    "CA.PA": "Carrefour",
}

macro_tickers = {
    "^FCHI": "CAC40_Index",
    "CL=F": "Oil_WTI",
    "BZ=F": "Oil_Brent",
    "GC=F": "Gold",
    "ALI=F": "Aluminium",
    "CT=F": "Cotton"   # textile proxy
}

bond_tickers = {
    "DE10Y.BE": "Germany_10Y",
    "FR10Y.BE": "France_10Y"
}

DEFAULT_START = "2015-01-02"
DEFAULT_END = "2025-01-01"


target_variable = ['Airbus',
'Air Liquide',
'Alstom',
'ArcelorMittal',
'AXA',
'BNP Paribas',
'Capgemini',
'Carrefour',
'Crédit Agricole',
'Vinci',
'Engie',
'EssilorLuxottica',
'Hermès',
'Kering',
"L'Oréal",
'LVMH',
'Michelin',
'Orange',
'Publicis',
'Pernod Ricard',
'Société Générale',
'Schneider Electric',
'Sanofi',
'Stellantis',
'STMicroelectronics',
'Technip Energies',
'Thales',
'Unibail-Rodamco-Westfield',
'Veolia',
'Vivendi',
'Worldline',
'Danone',
'Bouygues',
'Sodexo',
'Safran',
'Legrand',
'Unilever',
'Saint-Gobain',
'CAC40_Index']

explanatory_variables = ['Oil_WTI',
'Oil_Brent',
'Gold',
'Aluminium',
'Cotton',
'Germany_10Y',
'France_10Y']