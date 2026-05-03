import os
from typing import TypedDict
from langgraph.graph import StateGraph
from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
from langgraph.graph import END
load_dotenv()
api_key = os.getenv("MISTRAL_API_KEY")
llm = ChatMistralAI(model="mistral-small-latest", api_key=api_key)

class TriageState(TypedDict):
    symptomes: str
    gravite: str
    decision: str
 
def evaluation(state: TriageState) -> dict:
    prompt = f"""
Tu es un système de triage automatique, PAS un médecin.
Analyse ces symptômes : {state['symptomes']}
Réponds UNIQUEMENT par UN SEUL MOT parmi ces trois options exactes :
- faible
- modérée  
- élevée
Aucun autre mot. Aucune explication.
"""
    reponse = llm.invoke(prompt)
    texte = reponse.content
    return {"gravite": texte}

def urgence(state: TriageState) -> dict:
    return {"decision": "Orientation : URGENCE — Prise en charge immédiate requise."}

def consultation(state: TriageState) -> dict:
    return {"decision": "Orientation : CONSULTATION — Rendez-vous médical recommandé."}

def salle_attente(state: TriageState) -> dict:
    return {"decision": "Orientation : SALLE D'ATTENTE — Surveillance standard."}

def triage(state: TriageState) -> str:
    gravite = state["gravite"].strip().lower()
    if "élevée" in gravite:
        return "urgence"
    elif "modérée" in gravite:
        return "consultation"
    else:
        return "salle_attente"
    
# 1. Créer le graphe
graph = StateGraph(TriageState)

# 2. Ajouter les nœuds
graph.add_node("evaluation", evaluation)
graph.add_node("urgence", urgence)
graph.add_node("consultation", consultation)
graph.add_node("salle_attente", salle_attente)

# 3. Définir le point d'entrée
graph.set_entry_point("evaluation")

# 4. Ajouter l'edge conditionnel
graph.add_conditional_edges(
    "evaluation",
    triage,
    {
        "urgence": "urgence",
        "consultation": "consultation",
        "salle_attente": "salle_attente"
    }
)

# 5. Définir les points de fin
graph.add_edge("urgence", END)
graph.add_edge("consultation", END)
graph.add_edge("salle_attente", END)

# 6. Compiler
app = graph.compile()
while True:
    resultat = app.invoke({"symptomes": input("symptômes : "), "gravite": "", "decision": ""})
    print(resultat["decision"])