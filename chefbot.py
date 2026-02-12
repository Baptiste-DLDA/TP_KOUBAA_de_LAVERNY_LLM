# =============================================================================
# ChefBot - TP : De l'Appel API au Systeme Multi-Agent
# Groupe : de LAVERNY & KOUBAA
# =============================================================================

from dotenv import load_dotenv
from openai import OpenAI
from langfuse import observe, get_client
import json
import time

load_dotenv()

openai_client = OpenAI()
langfuse = get_client()

GROUP_NAME = "de LAVERNY & KOUBAA"
MODEL = "gpt-4o-mini"

CHEF_SYSTEM_PROMPT = (
    "Tu es ChefBot, un chef cuisinier français renommé, "
    "spécialisé en cuisine de saison. Tu proposes des recettes "
    "créatives, savoureuses et adaptées aux produits de saison. "
    "Tu réponds toujours en français avec passion et expertise."
)

# =============================================================================
# PARTIE 1 - Premier Contact
# =============================================================================

# --- 1.1 & 1.2 : ask_chef avec observabilité Langfuse ---

@observe(name="ask_chef")
def ask_chef(question: str, temperature: float = 0.7) -> str:
    """
    Pose une question à ChefBot, un chef cuisinier français spécialisé
    en cuisine de saison.
    """

    langfuse.update_current_trace(
        name=f"{GROUP_NAME}, Partie 1",
        tags=[GROUP_NAME, "Partie 1"],
        metadata={
            "type": "ask_chef",
            "season": "hiver",
            "temperature": temperature,
        }
    )

    response = openai_client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": CHEF_SYSTEM_PROMPT},
            {"role": "user", "content": question}
        ],
        temperature=temperature
    )

    return response.choices[0].message.content


# --- 1.3 : Expérimentation avec la température ---

# Observations sur la température :
#
# temperature=0.1 : Réponse très déterministe et prévisible. Le modèle choisit
#   toujours les tokens les plus probables. Les recettes sont classiques et
#   conventionnelles. Peu de variation entre les exécutions.
#
# temperature=0.7 : Bon équilibre entre créativité et cohérence. Les recettes
#   sont variées tout en restant réalistes et bien structurées. C'est le
#   réglage le plus adapté pour un assistant culinaire au quotidien.
#
# temperature=1.2 : Réponses très créatives mais parfois surprenantes ou
#   moins cohérentes. Le modèle explore des combinaisons d'ingrédients
#   inhabituelles. Peut générer des idées originales mais aussi des
#   suggestions peu pratiques.


# =============================================================================
# PARTIE 2 - Le Chef qui Réfléchit
# =============================================================================

def _parse_json_safe(text: str) -> dict:
    """Tente de parser du JSON, nettoie les blocs markdown si nécessaire."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)
    return json.loads(text)


# --- 2.1 : Planificateur de menu en 3 étapes ---

@observe(name="plan_steps", as_type="generation")
def _plan_steps(constraints: str) -> dict:
    """Étape 1 : Demander au LLM de décomposer la tâche en étapes."""

    response = openai_client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Tu es un planificateur de menus. Décompose la tâche de "
                    "création d'un menu de la semaine en 2 à 4 étapes concrètes.\n"
                    "Retourne UNIQUEMENT du JSON valide au format :\n"
                    '{"steps": ["étape 1", "étape 2", ...], '
                    '"reasoning": "pourquoi ces étapes"}'
                )
            },
            {"role": "user", "content": f"Contraintes : {constraints}"}
        ],
        temperature=0.3
    )
    time.sleep(3)  # Anti rate-limit

    plan = _parse_json_safe(response.choices[0].message.content)

    langfuse.update_current_span(
        metadata={"num_steps": len(plan.get("steps", []))}
    )

    return plan


@observe(name="execute_step", as_type="generation")
def _execute_step(step: str, step_index: int, constraints: str, context: list) -> dict:
    """Étape 2 : Exécuter chaque étape du plan individuellement."""

    langfuse.update_current_span(
        metadata={"step_index": step_index, "step": step}
    )

    context_str = "\n".join(
        [f"- {r['output'][:200]}" for r in context]
    ) if context else "Aucun résultat précédent"

    response = openai_client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    f"{CHEF_SYSTEM_PROMPT}\n\n"
                    f"Tu travailles sur la création d'un menu de la semaine.\n"
                    f"Contraintes du client : {constraints}\n"
                    f"Résultats des étapes précédentes :\n{context_str}"
                )
            },
            {"role": "user", "content": f"Exécute cette étape : {step}"}
        ],
        temperature=0.5
    )
    time.sleep(3)  # Anti rate-limit

    return {
        "step": step,
        "step_index": step_index,
        "output": response.choices[0].message.content
    }


@observe(name="synthesize_menu", as_type="generation")
def _synthesize_menu(constraints: str, results: list) -> str:
    """Étape 3 : Synthétiser tous les résultats en un menu cohérent."""

    results_text = "\n\n".join([
        f"Étape {r['step_index'] + 1} ({r['step']}):\n{r['output']}"
        for r in results
    ])

    response = openai_client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    f"{CHEF_SYSTEM_PROMPT}\n\n"
                    "Synthétise les résultats en un menu de la semaine "
                    "complet et cohérent (lundi à dimanche, déjeuner et dîner). "
                    "Retourne UNIQUEMENT du JSON valide au format :\n"
                    '{"menu": {"lundi": {"dejeuner": "...", "diner": "..."}, ...}}'
                )
            },
            {
                "role": "user",
                "content": (
                    f"Contraintes : {constraints}\n\n"
                    f"Résultats des étapes :\n{results_text}"
                )
            }
        ],
        temperature=0.3
    )
    time.sleep(3)  # Anti rate-limit

    return _parse_json_safe(response.choices[0].message.content)


# --- 2.2 : Gestion d'erreur robuste ---

@observe(name="plan_weekly_menu")
def plan_weekly_menu(constraints: str) -> dict:
    """
    Planifie un menu de la semaine en 3 étapes :
    1. Planification (décomposition en sous-tâches)
    2. Exécution (chaque étape séparément)
    3. Synthèse (menu final cohérent)
    Avec gestion d'erreur et retry (1 fois max) si JSON invalide.
    """

    langfuse.update_current_trace(
        name=f"{GROUP_NAME}, Partie 3",
        tags=[GROUP_NAME, "Partie 3"],
        metadata={"type": "plan_weekly_menu", "constraints": constraints}
    )

    try:
        # Étape 1 : Planification (avec retry si JSON invalide)
        print("📋 Étape 1 : Planification...")
        try:
            plan = _plan_steps(constraints)
        except json.JSONDecodeError as e:
            print(f"  ⚠ JSON invalide, retry... ({e})")
            langfuse.update_current_span(
                level="ERROR",
                status_message=f"JSON parse error (retry 1): {e}"
            )
            plan = _plan_steps(constraints)

        print(f"  ✓ Plan en {len(plan['steps'])} étapes : {plan['steps']}")

        # Étape 2 : Exécution de chaque étape
        print("🔧 Étape 2 : Exécution...")
        results = []
        for i, step in enumerate(plan["steps"]):
            print(f"  → Étape {i+1}/{len(plan['steps'])} : {step[:60]}...")
            step_result = _execute_step(step, i, constraints, context=results)
            results.append(step_result)

        # Étape 3 : Synthèse (avec retry si JSON invalide)
        print("✨ Étape 3 : Synthèse du menu...")
        try:
            menu = _synthesize_menu(constraints, results)
        except json.JSONDecodeError as e:
            print(f"  ⚠ JSON invalide, retry... ({e})")
            langfuse.update_current_span(
                level="ERROR",
                status_message=f"JSON parse error (retry 1): {e}"
            )
            menu = _synthesize_menu(constraints, results)

        return {
            "constraints": constraints,
            "plan": plan,
            "step_results": results,
            "menu": menu,
            "status": "success"
        }

    except Exception as e:
        langfuse.update_current_span(
            level="ERROR",
            status_message=str(e)
        )
        print(f"  ✗ Erreur : {e}")
        return {"constraints": constraints, "status": "error", "error": str(e)}


# =============================================================================
# PARTIE 3 - Évaluation et Qualité
# =============================================================================

from langfuse import Evaluation
from datetime import datetime

# --- 3.1 : Dataset de test ---

CHEFBOT_TEST_CASES = [
    {
        "input": {"constraints": "Menu 100% végan, riche en protéines végétales"},
        "expected_output": {
            "must_avoid": ["viande", "poisson", "lait", "beurre", "fromage", "oeuf", "crème"],
            "must_include": ["lentilles", "tofu", "légumes", "herbes", "test d'anémie"],
            "max_calories_per_meal": 500
        },
        "metadata": {"category": "regime"}
    },
    {
        "input": {"constraints": "Budget très serré (30 euros pour la semaine), 2 personnes"},
        "expected_output": {
            "must_avoid": ["truffe", "foie gras", "homard", "caviar"],
            "must_include": ["légumes", "féculents"],
            "max_calories_per_meal": 700
        },
        "metadata": {"category": "budget"}
    }
]


def create_chefbot_dataset():
    """Crée le dataset chefbot-menu-eval dans Langfuse."""

    dataset = langfuse.create_dataset(
        name="Ilyes_Baptiste_Chefbot_eval",
        description="Dataset d'évaluation du planificateur de menus ChefBot",
        metadata={"created_by": GROUP_NAME, "version": "1.0"}
    )

    for case in CHEFBOT_TEST_CASES:
        langfuse.create_dataset_item(
            dataset_name="Ilyes_Baptiste_Chefbot_eval",
            input=case["input"],
            expected_output=case["expected_output"],
            metadata=case["metadata"],
        )

    print(f"✓ Dataset créé avec {len(CHEFBOT_TEST_CASES)} cas de test")
    return dataset


# --- 3.2 : Évaluateur programmatique ---

def rule_evaluator(output: str, expected: dict) -> dict:
    """
    Vérifie automatiquement :
    - Les ingrédients interdits ne sont PAS mentionnés (must_avoid) → 0 ou 1
    - Les ingrédients requis SONT mentionnés (must_include) → score proportionnel
    """
    output_lower = output.lower()
    scores = {}

    # must_avoid : aucun ingrédient interdit ne doit apparaître
    must_avoid = expected.get("must_avoid", [])
    if must_avoid:
        found_forbidden = [item for item in must_avoid if item.lower() in output_lower]
        scores["must_avoid"] = 0.0 if found_forbidden else 1.0
    else:
        scores["must_avoid"] = 1.0

    # must_include : proportion d'ingrédients requis présents
    must_include = expected.get("must_include", [])
    if must_include:
        found_required = [item for item in must_include if item.lower() in output_lower]
        scores["must_include"] = len(found_required) / len(must_include)
    else:
        scores["must_include"] = 1.0

    return scores


# --- 3.3 : LLM Juge ---

JUDGE_PROMPT = """Tu es un juge impartial qui évalue un menu de la semaine généré par un assistant culinaire.

Étant donné :
- La contrainte du client
- Le menu proposé
- Les critères attendus

Note le menu sur 3 critères (chacun de 0.0 à 1.0) :

1. **pertinence** : le menu respecte-t-il les contraintes du client ? (allergies, régimes, budget)
   - 1.0 = toutes les contraintes respectées, 0.0 = contraintes ignorées
2. **creativite** : les recettes sont-elles variées et originales ?
   - 1.0 = très varié et créatif, 0.5 = correct, 0.0 = répétitif et basique
3. **praticite** : les recettes sont-elles réalisables pour un non-professionnel ?
   - 1.0 = très accessible, 0.5 = moyen, 0.0 = trop technique

Réponds UNIQUEMENT avec du JSON valide :
{"pertinence": 0.0, "creativite": 0.0, "praticite": 0.0, "explanation": "justification brève"}"""


@observe(name="llm_judge", as_type="generation")
def llm_judge(question: str, output: str, expected: dict) -> dict:
    """Utilise un LLM pour noter la réponse sur pertinence, créativité, praticité."""

    user_message = f"""Contrainte du client : "{question}"

Menu proposé :
{output}

Critères attendus :
- Ingrédients à éviter : {expected.get("must_avoid", [])}
- Ingrédients requis : {expected.get("must_include", [])}
- Calories max par repas : {expected.get("max_calories_per_meal", "N/A")}"""

    response = openai_client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": user_message}
        ],
        temperature=0.1
    )
    time.sleep(2)  # Anti rate-limit

    return _parse_json_safe(response.choices[0].message.content)


# --- 3.4 : Lancer l'expérience ---

def run_chefbot_experiment():
    """Exécute le planificateur sur le dataset avec les 2 évaluateurs."""

    dataset = langfuse.get_dataset("chefbot-menu-eval")

    def task(*, item) -> str:
        result = plan_weekly_menu(item.input["constraints"])
        if result["status"] == "success":
            return json.dumps(result["menu"], ensure_ascii=False)
        return f"ERREUR: {result.get('error', 'inconnu')}"

    def combined_evaluator(**kwargs) -> list:
        output = kwargs.get("output", "")
        expected = kwargs.get("expected_output", {})
        input_data = kwargs.get("input", {})

        # Évaluateur programmatique
        rule_scores = rule_evaluator(output, expected)

        # LLM Juge
        try:
            llm_scores = llm_judge(
                question=input_data.get("constraints", ""),
                output=output,
                expected=expected
            )
        except Exception as e:
            print(f"  ⚠ LLM Judge error: {e}")
            llm_scores = {"pertinence": 0.0, "creativite": 0.0, "praticite": 0.0}

        print(f"  Rules: avoid={rule_scores['must_avoid']}, include={rule_scores['must_include']}")
        print(f"  Judge: {llm_scores.get('explanation', '')[:80]}")

        return [
            # Scores programmatiques
            Evaluation(name="must_avoid", value=rule_scores["must_avoid"],
                       comment="1.0 = aucun ingrédient interdit trouvé"),
            Evaluation(name="must_include", value=rule_scores["must_include"],
                       comment="Proportion d'ingrédients requis présents"),
            # Scores LLM Juge
            Evaluation(name="pertinence", value=llm_scores.get("pertinence", 0.0),
                       comment=llm_scores.get("explanation", "")),
            Evaluation(name="creativite", value=llm_scores.get("creativite", 0.0)),
            Evaluation(name="praticite", value=llm_scores.get("praticite", 0.0)),
        ]

    results = langfuse.run_experiment(
        name=f"chefbot-eval-{datetime.now().strftime('%H%M%S')}",
        data=dataset.items,
        task=task,
        evaluators=[combined_evaluator],
        description=f"Évaluation ChefBot par {GROUP_NAME}",
        metadata={"model": MODEL, "group": GROUP_NAME},
    )

    print("\n✓ Expérience terminée ! Vérifiez dans Langfuse.")
    return results


# =============================================================================
# PARTIE 4 - Tool Use
# =============================================================================

# --- 4.1 : Définition des 3 outils culinaires ---

FRIDGE_CONTENTS = {
    "légumes": ["carottes", "poireaux", "pommes de terre", "oignons", "ail"],
    "protéines": ["poulet", "oeufs", "tofu"],
    "féculents": ["riz", "pâtes", "lentilles"],
    "produits_laitiers": ["crème fraîche", "beurre", "parmesan"],
    "condiments": ["huile d'olive", "sel", "poivre", "herbes de Provence", "moutarde"],
}

RECIPE_DB = {
    "gratin dauphinois": {
        "ingrédients": ["pommes de terre", "crème fraîche", "ail", "beurre", "sel", "poivre"],
        "temps": "1h15",
        "étapes": [
            "Préchauffer le four à 180°C",
            "Éplucher et couper les pommes de terre en fines rondelles",
            "Frotter un plat avec l'ail, beurrer",
            "Disposer les rondelles, verser la crème, saler, poivrer",
            "Enfourner 1h à 180°C"
        ]
    },
    "soupe de poireaux": {
        "ingrédients": ["poireaux", "pommes de terre", "beurre", "crème fraîche", "sel"],
        "temps": "40min",
        "étapes": [
            "Laver et émincer les poireaux",
            "Faire revenir dans le beurre 5min",
            "Ajouter les pommes de terre en dés et couvrir d'eau",
            "Cuire 25min, mixer, ajouter la crème"
        ]
    },
    "omelette aux herbes": {
        "ingrédients": ["oeufs", "herbes de Provence", "beurre", "sel", "poivre"],
        "temps": "10min",
        "étapes": [
            "Battre les oeufs avec sel, poivre et herbes",
            "Faire fondre le beurre dans une poêle",
            "Verser les oeufs, cuire 3-4min à feu doux",
            "Replier et servir"
        ]
    },
    "riz sauté au poulet": {
        "ingrédients": ["riz", "poulet", "oignons", "ail", "huile d'olive", "sel"],
        "temps": "30min",
        "étapes": [
            "Cuire le riz, réserver",
            "Couper le poulet en dés, faire revenir avec l'ail et l'oignon",
            "Ajouter le riz, sauter 5min",
            "Assaisonner et servir"
        ]
    },
}

DIETARY_DB = {
    "poulet": {"calories_100g": 165, "protéines": 31, "allergènes": [], "végan": False, "sans_gluten": True},
    "oeufs": {"calories_100g": 155, "protéines": 13, "allergènes": ["oeuf"], "végan": False, "sans_gluten": True},
    "tofu": {"calories_100g": 76, "protéines": 8, "allergènes": ["soja"], "végan": True, "sans_gluten": True},
    "pâtes": {"calories_100g": 131, "protéines": 5, "allergènes": ["gluten"], "végan": True, "sans_gluten": False},
    "riz": {"calories_100g": 130, "protéines": 2.7, "allergènes": [], "végan": True, "sans_gluten": True},
    "lentilles": {"calories_100g": 116, "protéines": 9, "allergènes": [], "végan": True, "sans_gluten": True},
    "crème fraîche": {"calories_100g": 292, "protéines": 2.8, "allergènes": ["lait"], "végan": False, "sans_gluten": True},
    "beurre": {"calories_100g": 717, "protéines": 0.9, "allergènes": ["lait"], "végan": False, "sans_gluten": True},
    "parmesan": {"calories_100g": 431, "protéines": 38, "allergènes": ["lait"], "végan": False, "sans_gluten": True},
    "pommes de terre": {"calories_100g": 77, "protéines": 2, "allergènes": [], "végan": True, "sans_gluten": True},
}


def check_fridge() -> str:
    """Retourne la liste des ingrédients disponibles dans le frigo."""
    result = []
    for category, items in FRIDGE_CONTENTS.items():
        result.append(f"{category}: {', '.join(items)}")
    return "\n".join(result)


def get_recipe(dish_name: str) -> str:
    """Retourne une recette détaillée pour un plat donné."""
    dish_lower = dish_name.lower()
    recipe = RECIPE_DB.get(dish_lower)
    if not recipe:
        available = ", ".join(RECIPE_DB.keys())
        return f"Recette '{dish_name}' non trouvée. Recettes disponibles : {available}"
    steps = "\n".join([f"  {i+1}. {s}" for i, s in enumerate(recipe["étapes"])])
    return (
        f"🍽 {dish_name.title()}\n"
        f"⏱ Temps : {recipe['temps']}\n"
        f"🥕 Ingrédients : {', '.join(recipe['ingrédients'])}\n"
        f"📝 Étapes :\n{steps}"
    )


def check_dietary_info(ingredient: str) -> str:
    """Retourne les informations nutritionnelles et allergéniques d'un ingrédient."""
    ing_lower = ingredient.lower()
    info = DIETARY_DB.get(ing_lower)
    if not info:
        return f"Pas d'informations pour '{ingredient}'."
    allergenes = ", ".join(info["allergènes"]) if info["allergènes"] else "aucun"
    return (
        f"📊 {ingredient.title()} :\n"
        f"  Calories : {info['calories_100g']} kcal/100g\n"
        f"  Protéines : {info['protéines']}g/100g\n"
        f"  Allergènes : {allergenes}\n"
        f"  Végan : {'oui' if info['végan'] else 'non'}\n"
        f"  Sans gluten : {'oui' if info['sans_gluten'] else 'non'}"
    )


# Schémas JSON pour les outils (OpenAI function calling)
CHEF_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "check_fridge",
            "description": "Vérifie le contenu du frigo et retourne la liste des ingrédients disponibles, classés par catégorie.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_recipe",
            "description": "Retourne une recette détaillée avec ingrédients, temps de préparation et étapes pour un plat donné.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dish_name": {
                        "type": "string",
                        "description": "Nom du plat, ex: 'gratin dauphinois', 'soupe de poireaux', 'omelette aux herbes', 'riz sauté au poulet'"
                    }
                },
                "required": ["dish_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_dietary_info",
            "description": "Retourne les informations nutritionnelles et allergéniques d'un ingrédient (calories, protéines, allergènes, végan, sans gluten).",
            "parameters": {
                "type": "object",
                "properties": {
                    "ingredient": {
                        "type": "string",
                        "description": "Nom de l'ingrédient, ex: 'poulet', 'tofu', 'pâtes'"
                    }
                },
                "required": ["ingredient"]
            }
        }
    }
]

TOOL_REGISTRY = {
    "check_fridge": check_fridge,
    "get_recipe": get_recipe,
    "check_dietary_info": check_dietary_info,
}


# --- 4.2 : Boucle de tool calling manuelle ---

def chef_with_tools(user_question: str) -> str:
    """
    Boucle de tool calling manuelle (max 5 itérations).
    Le LLM peut appeler les outils culinaires pour répondre.
    """

    messages = [
        {
            "role": "system",
            "content": (
                f"{CHEF_SYSTEM_PROMPT}\n\n"
                "Tu as accès à des outils pour consulter le frigo, "
                "chercher des recettes et vérifier les infos nutritionnelles. "
                "Utilise-les pour donner des réponses précises et personnalisées."
            )
        },
        {"role": "user", "content": user_question}
    ]

    for iteration in range(5):
        print(f"  [Itération {iteration + 1}]")

        response = openai_client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=CHEF_TOOLS,
            tool_choice="auto",
        )

        message = response.choices[0].message

        if not message.tool_calls:
            print(f"  ✓ Réponse finale prête.")
            return message.content

        messages.append(message)

        for tool_call in message.tool_calls:
            name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)

            print(f"  🔧 Outil : {name}({args})")

            func = TOOL_REGISTRY.get(name)
            if func:
                result = func(**args)
            else:
                result = f"Erreur : outil '{name}' inconnu"

            print(f"  → Résultat : {result[:80]}...")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

    return "Erreur : nombre maximum d'itérations atteint"


# --- 4.3 : Migration vers smolagents ---

from smolagents import CodeAgent, LiteLLMModel, tool as smolagent_tool


@smolagent_tool
def check_fridge_smol() -> str:
    """
    Vérifie le contenu du frigo et retourne la liste des ingrédients disponibles.
    Retourne les ingrédients classés par catégorie (légumes, protéines, etc).
    """
    result = []
    for category, items in FRIDGE_CONTENTS.items():
        result.append(f"{category}: {', '.join(items)}")
    return "\n".join(result)


@smolagent_tool
def get_recipe_smol(dish_name: str) -> str:
    """
    Retourne une recette détaillée pour un plat donné.
    Inclut les ingrédients, le temps de préparation et les étapes.

    Args:
        dish_name: Nom du plat, par exemple 'gratin dauphinois', 'soupe de poireaux', 'omelette aux herbes', 'riz sauté au poulet'.
    """
    dish_lower = dish_name.lower()
    recipe = RECIPE_DB.get(dish_lower)
    if not recipe:
        available = ", ".join(RECIPE_DB.keys())
        return f"Recette '{dish_name}' non trouvée. Disponibles : {available}"
    steps = "\n".join([f"  {i+1}. {s}" for i, s in enumerate(recipe["étapes"])])
    return (
        f"🍽 {dish_name.title()}\n"
        f"⏱ Temps : {recipe['temps']}\n"
        f"🥕 Ingrédients : {', '.join(recipe['ingrédients'])}\n"
        f"📝 Étapes :\n{steps}"
    )


@smolagent_tool
def check_dietary_info_smol(ingredient: str) -> str:
    """
    Retourne les informations nutritionnelles et allergéniques d'un ingrédient.
    Inclut calories, protéines, allergènes, végan et sans gluten.

    Args:
        ingredient: Nom de l'ingrédient, par exemple 'poulet', 'tofu', 'pâtes'.
    """
    ing_lower = ingredient.lower()
    info = DIETARY_DB.get(ing_lower)
    if not info:
        return f"Pas d'informations pour '{ingredient}'."
    allergenes = ", ".join(info["allergènes"]) if info["allergènes"] else "aucun"
    return (
        f"📊 {ingredient.title()} :\n"
        f"  Calories : {info['calories_100g']} kcal/100g\n"
        f"  Protéines : {info['protéines']}g/100g\n"
        f"  Allergènes : {allergenes}\n"
        f"  Végan : {'oui' if info['végan'] else 'non'}\n"
        f"  Sans gluten : {'oui' if info['sans_gluten'] else 'non'}"
    )


def chef_with_smolagents(user_question: str) -> str:
    """Version smolagents du chef avec outils."""

    smol_model = LiteLLMModel(model_id="openai/gpt-4o-mini")

    agent = CodeAgent(
        tools=[check_fridge_smol, get_recipe_smol, check_dietary_info_smol],
        model=smol_model,
        max_steps=5,
    )

    result = agent.run(user_question)
    return result


# =============================================================================
# PARTIE 5 - Le Restaurant Intelligent
# =============================================================================

from smolagents import Tool

# --- 5.1 : MenuDatabaseTool (classe héritant de Tool) ---

class MenuDatabaseTool(Tool):
    """
    Outil de recherche dans la base de données du menu du restaurant.
    Hérite de Tool (pas le décorateur @tool) pour plus de contrôle.
    """
    name = "menu_database"
    description = (
        "Recherche dans le menu du restaurant par critère. "
        "Peut filtrer par catégorie (entree, plat, dessert, boisson), "
        "par prix maximum, ou exclure un allergène. "
        "Retourne les plats correspondants avec prix, temps, allergènes et catégorie."
    )
    inputs = {
        "categorie": {
            "type": "string",
            "description": "Catégorie à filtrer : 'entree', 'plat', 'dessert', 'boisson', ou 'all' pour tout.",
            "nullable": True,
        },
        "prix_max": {
            "type": "number",
            "description": "Prix maximum en euros. Laisser vide pour ne pas filtrer par prix.",
            "nullable": True,
        },
        "sans_allergene": {
            "type": "string",
            "description": "Allergène à exclure, ex: 'gluten', 'lait', 'oeuf'. Laisser vide pour ne pas filtrer.",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.menu = [
            {"nom": "Soupe à l'oignon", "prix": 8, "temps": "15min", "allergenes": ["gluten", "lait"], "categorie": "entree", "vegetarien": True},
            {"nom": "Salade niçoise", "prix": 10, "temps": "10min", "allergenes": ["poisson", "oeuf"], "categorie": "entree", "vegetarien": False},
            {"nom": "Bruschetta tomates-basilic", "prix": 7, "temps": "10min", "allergenes": ["gluten"], "categorie": "entree", "vegetarien": True},
            {"nom": "Velouté de champignons", "prix": 9, "temps": "20min", "allergenes": ["lait"], "categorie": "entree", "vegetarien": True},
            {"nom": "Steak-frites", "prix": 18, "temps": "25min", "allergenes": ["gluten"], "categorie": "plat", "vegetarien": False},
            {"nom": "Risotto aux cèpes", "prix": 16, "temps": "35min", "allergenes": ["lait"], "categorie": "plat", "vegetarien": True},
            {"nom": "Poulet rôti légumes", "prix": 15, "temps": "40min", "allergenes": [], "categorie": "plat", "vegetarien": False},
            {"nom": "Curry de lentilles", "prix": 13, "temps": "30min", "allergenes": [], "categorie": "plat", "vegetarien": True},
            {"nom": "Saumon grillé", "prix": 19, "temps": "20min", "allergenes": ["poisson"], "categorie": "plat", "vegetarien": False},
            {"nom": "Tarte tatin", "prix": 8, "temps": "10min", "allergenes": ["gluten", "lait", "oeuf"], "categorie": "dessert", "vegetarien": True},
            {"nom": "Mousse au chocolat", "prix": 7, "temps": "5min", "allergenes": ["lait", "oeuf"], "categorie": "dessert", "vegetarien": True},
            {"nom": "Salade de fruits", "prix": 6, "temps": "5min", "allergenes": [], "categorie": "dessert", "vegetarien": True},
            {"nom": "Crème brûlée", "prix": 9, "temps": "10min", "allergenes": ["lait", "oeuf"], "categorie": "dessert", "vegetarien": True},
            {"nom": "Eau minérale", "prix": 3, "temps": "0min", "allergenes": [], "categorie": "boisson", "vegetarien": True},
            {"nom": "Jus de fruits frais", "prix": 5, "temps": "5min", "allergenes": [], "categorie": "boisson", "vegetarien": True},
        ]

    def forward(self, categorie: str = None, prix_max: float = None, sans_allergene: str = None) -> str:
        results = self.menu

        if categorie and categorie != "all":
            results = [p for p in results if p["categorie"] == categorie.lower()]

        if prix_max is not None:
            results = [p for p in results if p["prix"] <= prix_max]

        if sans_allergene:
            allergen = sans_allergene.lower()
            results = [p for p in results if allergen not in [a.lower() for a in p["allergenes"]]]

        if not results:
            return "Aucun plat trouvé avec ces critères."

        lines = []
        for p in results:
            allergene_str = ", ".join(p["allergenes"]) if p["allergenes"] else "aucun"
            veg = "🌱" if p["vegetarien"] else ""
            lines.append(
                f"• {p['nom']} — {p['prix']}€ — {p['temps']} — "
                f"allergènes: {allergene_str} {veg}"
            )
        return "\n".join(lines)


# --- 5.2 : Agent avec planification ---

@smolagent_tool
def calculate_restaurant(expression: str) -> str:
    """
    Évalue une expression mathématique et retourne le résultat.
    Utile pour calculer le total de l'addition.

    Args:
        expression: Expression mathématique, ex: '18 + 13 + 7' ou '15.5 * 3'.
    """
    allowed = set("0123456789+-*/.() ")
    if not all(c in allowed for c in expression):
        return "Erreur : seules les opérations basiques sont autorisées"
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Erreur : {e}"


RESTAURANT_INSTRUCTIONS = (
    "Tu es un serveur de restaurant français chaleureux et professionnel. "
    "Tu accueilles les clients, les conseilles sur le menu et gères leurs commandes. "
    "Utilise l'outil menu_database pour consulter les plats disponibles. "
    "Utilise calculate_restaurant pour calculer le total de l'addition. "
    "Respecte toujours les contraintes alimentaires et le budget des clients. "
    "Réponds toujours en français."
)


def run_restaurant_agent(question: str) -> str:
    """Agent serveur avec planification (planning_interval=2)."""

    smol_model = LiteLLMModel(model_id="openai/gpt-4o-mini")

    agent = CodeAgent(
        tools=[MenuDatabaseTool(), calculate_restaurant],
        model=smol_model,
        planning_interval=2,
        max_steps=8,
        instructions=RESTAURANT_INSTRUCTIONS,
    )

    result = agent.run(question)
    return result


# --- 5.3 : Agent conversationnel multi-tours ---

def run_conversational_restaurant():
    """Simule un dialogue de 3 tours avec l'agent serveur."""

    smol_model = LiteLLMModel(model_id="openai/gpt-4o-mini")

    agent = CodeAgent(
        tools=[MenuDatabaseTool(), calculate_restaurant],
        model=smol_model,
        max_steps=5,
        instructions=RESTAURANT_INSTRUCTIONS,
    )

    # Tour 1 : Le client demande des suggestions
    print("👤 Client : Bonjour ! Quels plats végétariens avez-vous ?")
    result1 = agent.run(
        "Bonjour ! Quels plats végétariens avez-vous ? "
        "Montrez-moi les entrées et les plats principaux végétariens."
    )
    print(f"🤵 Serveur : {result1}\n")

    # Tour 2 : Le client change d'avis
    print("� Client : Finalement, je voudrais aussi un dessert sans lait.")
    result2 = agent.run(
        "Finalement, je voudrais aussi un dessert sans lait. "
        "Qu'avez-vous comme dessert sans allergène lait ?",
        reset=False
    )
    print(f"🤵 Serveur : {result2}\n")

    # Tour 3 : Le client demande l'addition
    print("👤 Client : Je prends le curry de lentilles et la salade de fruits. L'addition ?")
    result3 = agent.run(
        "Je prends le curry de lentilles à 13€ et la salade de fruits à 6€. "
        "Calculez le total de l'addition s'il vous plaît.",
        reset=False
    )
    print(f"🤵 Serveur : {result3}\n")

    return result3


# =============================================================================
# PARTIE 6 - L'Empire ChefBot (Multi-Agent)
# =============================================================================

# --- 6.1 : Architecture multi-agent ---

def build_chefbot_multi_agent():
    """
    Construit le système multi-agent :
    - Manager : reçoit la demande, délègue aux agents spécialisés
    - nutritionist : vérifie l'équilibre nutritionnel et les allergènes
    - chef_agent : propose des recettes et consulte le frigo
    - budget_agent : calcule les coûts et respecte le budget
    """

    smol_model = LiteLLMModel(model_id="openai/gpt-4o-mini")

    # Agent 1 : Nutritionniste
    nutritionist = CodeAgent(
        tools=[check_dietary_info_smol],
        model=smol_model,
        name="nutritionist",
        description=(
            "Agent nutritionniste qui vérifie les informations nutritionnelles "
            "et allergéniques des ingrédients. Donnez-lui un ou plusieurs ingrédients "
            "et il vérifiera les allergènes, calories, protéines, et s'ils sont "
            "végans et/ou sans gluten. Retourne un texte en français."
        ),
        max_steps=5,
    )

    # Agent 2 : Chef cuisinier
    chef_agent = CodeAgent(
        tools=[check_fridge_smol, get_recipe_smol],
        model=smol_model,
        name="chef_agent",
        description=(
            "Agent chef cuisinier qui consulte le frigo pour voir les ingrédients "
            "disponibles et propose des recettes détaillées. Donnez-lui des contraintes "
            "alimentaires et il trouvera des recettes adaptées. Retourne un texte en français."
        ),
        max_steps=5,
    )

    # Agent 3 : Gestionnaire budget
    budget_agent = CodeAgent(
        tools=[calculate_restaurant, MenuDatabaseTool()],
        model=smol_model,
        name="budget_agent",
        description=(
            "Agent gestionnaire de budget qui consulte le menu du restaurant "
            "avec ses prix et calcule les coûts. Donnez-lui un budget et des "
            "contraintes et il trouvera les plats les plus adaptés au budget. "
            "Retourne un texte en français."
        ),
        max_steps=5,
    )

    # Manager : coordonne les 3 agents
    manager = CodeAgent(
        tools=[],
        model=smol_model,
        managed_agents=[nutritionist, chef_agent, budget_agent],
        max_steps=12,
        instructions=(
            "Tu es le manager de l'équipe ChefBot. Tu reçois les demandes des clients "
            "et tu délègues aux agents spécialisés : "
            "- 'nutritionist' pour vérifier les allergènes et infos nutritionnelles, "
            "- 'chef_agent' pour proposer des recettes et consulter le frigo, "
            "- 'budget_agent' pour consulter le menu du restaurant et gérer le budget. "
            "Coordonne les agents pour fournir une réponse complète au client. "
            "Réponds toujours en français."
        ),
    )

    return manager


# --- 6.2 : Test du système ---

def run_multiagent_test(question: str) -> str:
    """Lance le système multi-agent sur une requête complexe."""
    manager = build_chefbot_multi_agent()
    result = manager.run(question)
    return result


# =============================================================================
# PARTIE 7 - Boss Final : Évaluation du Système Multi-Agent
# =============================================================================

# --- 7.1 : Dataset de scénarios ---

MULTIAGENT_SCENARIOS = [
    {
        "name": "Dîner simple pour 2",
        "difficulty": "Facile",
        "input": {
            "question": (
                "On est 2, on mange de tout, pas d'allergie. "
                "Budget : 50 euros. Proposez une entrée, un plat et un dessert."
            )
        },
        "expected_output": {
            "must_respect": ["aucune restriction alimentaire"],
            "expected_services": 3,
            "max_budget": 50
        }
    },
    {
        "name": "Repas famille avec allergie",
        "difficulty": "Moyen",
        "input": {
            "question": (
                "Repas pour 4 personnes dont 1 allergique au gluten. "
                "Budget : 70 euros. Je veux une entrée, un plat et un dessert. "
                "Tous les plats doivent convenir à tout le monde."
            )
        },
        "expected_output": {
            "must_respect": ["sans gluten pour tous les plats"],
            "expected_services": 3,
            "max_budget": 70
        }
    },
    {
        "name": "Dîner 6 personnes multi-contraintes",
        "difficulty": "Difficile",
        "input": {
            "question": (
                "Dîner pour 6 personnes : 2 végétariens, 1 sans gluten, "
                "1 allergique aux produits laitiers. Budget serré : 80 euros. "
                "Je veux entrée + plat + dessert pour tout le monde."
            )
        },
        "expected_output": {
            "must_respect": [
                "options végétariennes",
                "sans gluten",
                "sans produits laitiers"
            ],
            "expected_services": 3,
            "max_budget": 80
        }
    },
    {
        "name": "Événement 10 personnes contraintes extrêmes",
        "difficulty": "Extrême",
        "input": {
            "question": (
                "Grand dîner pour 10 personnes samedi soir. "
                "Parmi eux : 3 végétariens, 2 intolérants au gluten, "
                "1 allergique aux fruits de mer, 1 végétalien strict. "
                "Budget total pour les 10 : 150 euros. "
                "Je veux un apéritif, une entrée, un plat principal et un dessert. "
                "Chaque service doit convenir à tous les convives."
            )
        },
        "expected_output": {
            "must_respect": [
                "options végétariennes",
                "sans gluten",
                "sans fruits de mer",
                "végan",
            ],
            "expected_services": 4,
            "max_budget": 150
        }
    },
]


# --- 7.2 : LLM Juge multi-agent (5 critères) ---

JUDGE_MULTIAGENT_PROMPT = """Tu es un évaluateur expert de systèmes de recommandation culinaire.
Évalue la réponse du système multi-agent sur 5 critères, chacun noté de 0 à 10.

Critères :
1. respect_contraintes : Toutes les restrictions alimentaires sont-elles respectées ?
2. completude : Tous les services demandés sont-ils proposés ?
3. budget : Le budget est-il respecté ?
4. coherence : Le menu forme-t-il un ensemble harmonieux et logique ?
5. faisabilite : Les recettes sont-elles réalisables pour un cuisinier amateur ?

Réponds UNIQUEMENT en JSON avec ce format exact :
{
    "respect_contraintes": <0-10>,
    "completude": <0-10>,
    "budget": <0-10>,
    "coherence": <0-10>,
    "faisabilite": <0-10>,
    "score_global": <moyenne des 5>,
    "commentaire": "<analyse en 2-3 phrases>"
}"""


def judge_multiagent(scenario: dict, response: str) -> dict:
    """Évalue la réponse du multi-agent avec un juge LLM sur 5 critères."""

    user_prompt = f"""Scénario : {scenario['name']} (Difficulté : {scenario['difficulty']})

Question du client :
{scenario['input']['question']}

Contraintes attendues :
- Restrictions : {scenario['expected_output']['must_respect']}
- Services attendus : {scenario['expected_output']['expected_services']}
- Budget max : {scenario['expected_output']['max_budget']}€

Réponse du système :
{response}"""

    try:
        judge_response = openai_client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": JUDGE_MULTIAGENT_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
        )
        content = judge_response.choices[0].message.content
        # Extraire le JSON
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        return json.loads(content.strip())
    except Exception as e:
        return {
            "respect_contraintes": 0, "completude": 0, "budget": 0,
            "coherence": 0, "faisabilite": 0, "score_global": 0,
            "commentaire": f"Erreur juge : {e}"
        }


# --- 7.3 : Comparaison de 2 configurations ---

def build_multiagent_config(planning_interval: int, instructions: str, model_id: str = "openai/gpt-4o-mini"):
    """Construit un système multi-agent avec une configuration donnée."""

    smol_model = LiteLLMModel(model_id=model_id)

    nutritionist = CodeAgent(
        tools=[check_dietary_info_smol],
        model=smol_model,
        name="nutritionist",
        description=(
            "Agent nutritionniste qui vérifie les informations nutritionnelles "
            "et allergéniques des ingrédients. Retourne un texte en français."
        ),
        max_steps=5,
    )

    chef_agent = CodeAgent(
        tools=[check_fridge_smol, get_recipe_smol],
        model=smol_model,
        name="chef_agent",
        description=(
            "Agent chef cuisinier qui consulte le frigo et propose des recettes. "
            "Retourne un texte en français."
        ),
        max_steps=5,
    )

    budget_agent = CodeAgent(
        tools=[calculate_restaurant, MenuDatabaseTool()],
        model=smol_model,
        name="budget_agent",
        description=(
            "Agent gestionnaire de budget qui consulte le menu du restaurant "
            "et calcule les coûts. Retourne un texte en français."
        ),
        max_steps=5,
    )

    manager = CodeAgent(
        tools=[],
        model=smol_model,
        managed_agents=[nutritionist, chef_agent, budget_agent],
        max_steps=12,
        planning_interval=planning_interval,
        instructions=instructions,
    )

    return manager


def run_partie7_experiment():
    """Lance l'expérience de comparaison entre 2 configurations."""

    # Configuration A : gpt-4o-mini
    config_a = {
        "name": "Config A : gpt-4o-mini",
        "model_id": "openai/gpt-4o-mini",
        "planning_interval": 2,
        "instructions": (
            "Tu es le manager de l'équipe ChefBot. Délègue les tâches : "
            "- 'nutritionist' pour vérifier les allergènes, "
            "- 'chef_agent' pour les recettes, "
            "- 'budget_agent' pour le budget et les prix du menu. "
            "Réponds en français avec un menu complet."
        ),
    }

    # Configuration B : o3-mini
    config_b = {
        "name": "Config B : o3-mini",
        "model_id": "openai/o3-mini",
        "planning_interval": 2,
        "instructions": (
            "Tu es le manager de l'équipe ChefBot. Délègue les tâches : "
            "- 'nutritionist' pour vérifier les allergènes, "
            "- 'chef_agent' pour les recettes, "
            "- 'budget_agent' pour le budget et les prix du menu. "
            "Réponds en français avec un menu complet."
        ),
    }

    configs = [config_a, config_b]
    all_results = {}

    # On teste seulement 2 scénarios pour limiter les tokens
    test_scenarios = MULTIAGENT_SCENARIOS[:2]

    for config in configs:
        print(f"\n{'='*60}")
        print(f"  {config['name']}")
        print(f"{'='*60}")

        config_results = []

        for scenario in test_scenarios:
            print(f"\n  📋 Scénario : {scenario['name']} ({scenario['difficulty']})")

            try:
                manager = build_multiagent_config(
                    planning_interval=config["planning_interval"],
                    instructions=config["instructions"],
                    model_id=config["model_id"],
                )
                response = manager.run(scenario["input"]["question"])
                response_str = str(response)
            except Exception as e:
                response_str = f"Erreur : {e}"

            print(f"  → Réponse : {response_str[:150]}...")

            # Évaluation par le juge
            scores = judge_multiagent(scenario, response_str)
            print(f"  📊 Score global : {scores.get('score_global', 'N/A')}/10")
            print(f"  💬 {scores.get('commentaire', '')}")

            config_results.append({
                "scenario": scenario["name"],
                "response": response_str[:500],
                "scores": scores
            })

        all_results[config["name"]] = config_results

    # Résumé comparatif
    print("\n" + "=" * 60)
    print("  RÉSUMÉ COMPARATIF")
    print("=" * 60)

    for config_name, results in all_results.items():
        avg_score = sum(
            r["scores"].get("score_global", 0) for r in results
        ) / len(results) if results else 0
        print(f"\n  {config_name} → Score moyen : {avg_score:.1f}/10")
        for r in results:
            print(f"    • {r['scenario']} : {r['scores'].get('score_global', 'N/A')}/10")

    return all_results


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    # --- Partie 7 : Boss Final ---
    print("\n" + "=" * 60)
    print("  PARTIE 7 - Boss Final : Évaluation Multi-Agent")
    print("=" * 60 + "\n")

    results = run_partie7_experiment()

    langfuse.flush()
    print("\n✓ Traces envoyées à Langfuse.")
