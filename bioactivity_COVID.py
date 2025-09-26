# Import necessary libraries

import pandas as pd # to create and manipulate dataframes
from chembl_webresource_client.new_client import new_client # to search for targets and activities
import numpy as np
from rdkit import Chem # to create and manipulate molecules
from rdkit.Chem import Descriptors, Lipinski
import seaborn as sns # to create and manipulate plots  
import matplotlib.pyplot as plt # to create and manipulate plots

# Target search for coronavirus

target = new_client.target
target_query = target.search('coronavirus')
targets = pd.DataFrame.from_dict(target_query)
targets

## Select and retrieve bioactivity data for Severe acute respiratory syndrome coronavirus 2 Replicase polyprotein 1ab (nineth entry)

selected_target = targets.target_chembl_id[9]
selected_target

# Retrieving only bioactivity data for for Severe acute respiratory syndrome coronavirus 2 Replicase polyprotein 1ab that are reported as IC 50  values in nM (nanomolar) unit.

activity = new_client.activity
res = activity.filter(target_chembl_id=selected_target).filter(standard_type="IC50")
res

# Transforming into dataframe

df = pd.DataFrame.from_dict(res)
df.head(2)

# Checking for missing values 

df.describe()
df
df[df.standard_value.notna()]

# There are 75 missing values, creating a dataframe without missing values

df2 = df[df.standard_value.notna()]
df2
df2.info()

# Labeling compounds as either being active, inactive or intermediate The bioactivity data is in the IC50 unit. 
# Compounds having values of less than 1000 nM will be considered to be active while those greater than 10,000 nM will be considered to be inactive. 
# As for those values in between 1,000 and 10,000 nM will be referred to as intermediate.

bioactive_class = []
for i in df2.standard_value:
    if float(i) <= 1000:
        bioactive_class.append("Acitve")
    elif float(i) >= 10000:
        bioactive_class.append("Inactive")

bioactive_class = pd.Series(bioactive_class, name = 'Bioactivity_class')
bioactive_class

# Creating the final da dataframe with prefered columns and bioativity classes.

selec = ['molecule_chembl_id', 'canonical_smiles', 'standard_value']
df3 = df2[selec]
df3

df4 = pd.concat([df3, bioactive_class], axis=1)
df4

# # Checking for missing values in the new dataframe

df4[df4.standard_value.notna()]
df5 = df4[df4.standard_value.notna() & df4.Bioactivity_class.notna()]
df5.info()

# Saving file as csv

df5.to_csv('bioactivity_data_preprocessed.csv', index=False)

# Lipinski descriptors function

df6 = pd.read_csv('bioactivity_data_preprocessed.csv')
df6 = df6.dropna()

def lipinski(smiles, verbose=False):

    moldata= []
    for elm in smiles:
        mol=Chem.MolFromSmiles(elm) 
        moldata.append(mol)
       
    baseData= np.arange(1,1)
    i=0  
    for mol in moldata:        
       
        desc_MolWt = Descriptors.MolWt(mol)
        desc_MolLogP = Descriptors.MolLogP(mol)
        desc_NumHDonors = Lipinski.NumHDonors(mol)
        desc_NumHAcceptors = Lipinski.NumHAcceptors(mol)
           
        row = np.array([desc_MolWt,
                        desc_MolLogP,
                        desc_NumHDonors,
                        desc_NumHAcceptors])   
    
        if(i==0):
            baseData=row
        else:
            baseData=np.vstack([baseData, row])
        i=i+1      
    
    columnNames=["MW","LogP","NumHDonors","NumHAcceptors"]   
    descriptors = pd.DataFrame(data=baseData,columns=columnNames)
    
    return descriptors

df_lipinski = lipinski(df6.canonical_smiles)
df_lipinski

## merging the two dataframes

df7 = pd.concat([df6, df_lipinski], axis=1)
df7 = df7.dropna()
df7

df7.to_csv('bioactivity_data_lipinski.csv', index=False)

# data visualization

df7 = pd.read_csv('bioactivity_data_lipinski.csv')
df7.head(5)
df7.info()

plt.figure(figsize=(12,8))

## count plot

sns.countplot(x='Bioactivity_class', data=df7)
plt.xlabel('Bioactivity Class', fontweight='bold')
plt.ylabel('Frequency', fontweight='bold')
plt.show()

## scater plot

sns.scatterplot(x='MW', y='LogP', data=df7, hue='Bioactivity_class', edgecolor='black', alpha=0.7)
plt.xlabel('MW', fontweight='bold')
plt.ylabel('LogP', fontweight='bold')
plt.title('Bioactityvity for Severe acute respiratory syndrome coronavirus 2', fontweight='bold')
plt.show()

# violin plot

sns.violinplot(x='Bioactivity_class', y='MW', data=df7)
plt.xlabel('Bioactivity Class', fontweight='bold')
plt.ylabel('MW', fontweight='bold')
plt.title('Bioactityvity for Severe acute respiratory syndrome coronavirus 2', fontweight='bold')
plt.show()

# Function to convert IC50 to pIC50

def pIC50(input):
    pIC50 = []

    for i in input['standard_value_norm']:
        molar = i*(10**-9)
        pIC50.append(-np.log10(molar))

    input['pIC50'] = pIC50
    x = input.drop("standard_value_norm", axis = 1)

    return x


# Function to normalize the data

def norm_value(input):
    norm= []

    for i in input['standard_value']:
        if i > 100000000:
            i = 100000000
        norm.append(i)
    
    input['standard_value_norm'] = norm
    x = input.drop("standard_value", axis = 1)
    return x

#combiing the datasets with normalized and pIC50 values

df_norm = norm_value(df7)
df_final = pIC50(df_norm)
df_final
