"""Ground-truth labels for generated pizzas, derived from the Pizzaïolo ontology.

Each generated pizza is a finite, closed-world interpretation: the depicted
objects (the pizza, every topping instance, the base and the flag of the
country of origin) are the domain, and the role assertions are exactly the
depicted ones (``hasTopping``, ``hasBase``, ``hasCountryOfOrigin``). Spiciness
values are not depicted; each topping gets a hidden spiciness object according
to the ``hasSpiciness some X`` restriction of its class.

Class membership is computed by evaluating the class definitions of the
ontology in this interpretation (named superclasses, equivalent class
definitions, ``some``/``only``/``value``/cardinality restrictions, Boolean
connectives). Role extensions are closed under sub-properties, inverses and
transitivity.
"""

import dataclasses
import os
import typing

import owlready2


@dataclasses.dataclass
class Scene:
    """A finite interpretation. Objects are identified by their index."""

    told_types: typing.List[typing.Set[str]] = dataclasses.field(default_factory=list)
    individuals: typing.List[typing.Optional[str]] = dataclasses.field(default_factory=list)
    visible: typing.List[bool] = dataclasses.field(default_factory=list)
    relations: typing.Dict[str, typing.Set[typing.Tuple[int, int]]] = dataclasses.field(default_factory=dict)

    def add(self, told_types=(), individual=None, visible=True) -> int:
        self.told_types.append(set(told_types))
        self.individuals.append(individual)
        self.visible.append(visible)
        return len(self.told_types) - 1

    def relate(self, prop: str, subject: int, obj: int):
        self.relations.setdefault(prop, set()).add((subject, obj))


def nominal(name: str) -> str:
    """Name of the concept ``{name}`` that stands in for a nominal."""
    return "{" + name + "}"


class PizzaOntology:
    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.world = owlready2.World()
        self.onto = self.world.get_ontology("file://" + self.path).load()
        self._classes = {c.name: c for c in self.onto.classes()}
        self._props = {p.name: p for p in self.onto.object_properties()}
        self._individuals = {i.name: i for i in self.onto.individuals()}
        self._ancestors = {name: {a.name for a in c.ancestors() if a is not owlready2.Thing}
                           for name, c in self._classes.items()}
        self._defined_below = {
            name: [d for d in c.descendants() if d.equivalent_to] for name, c in self._classes.items()
        }
        self._spiciness = {}
        for name, c in self._classes.items():
            for anc in c.ancestors():
                for r in anc.is_a:
                    if (isinstance(r, owlready2.Restriction) and r.property is self._props.get("hasSpiciness")
                            and r.type == owlready2.SOME and isinstance(r.value, owlready2.ThingClass)):
                        self._spiciness[name] = r.value.name

    # ------------------------------------------------------------------ #
    # Vocabulary
    # ------------------------------------------------------------------ #
    @property
    def class_names(self) -> typing.List[str]:
        """All named classes plus one nominal concept per named individual."""
        return sorted(self._classes) + sorted(nominal(i) for i in self._individuals)

    @property
    def role_names(self) -> typing.List[str]:
        return sorted(self._props)

    def named_subclasses(self, name: str) -> typing.List[str]:
        return sorted(d.name for d in self._classes[name].descendants() if d.name != name)

    def subsumptions(self) -> typing.List[typing.Tuple[str, str]]:
        """Told subsumptions ``A ⊑ B`` between named classes."""
        return sorted((c.name, s.name) for c in self._classes.values() for s in c.is_a
                      if isinstance(s, owlready2.ThingClass) and s is not owlready2.Thing)

    def disjointness(self) -> typing.List[typing.Tuple[str, str]]:
        pairs = set()
        for d in self.onto.disjoint_classes():
            members = [e.name for e in d.entities if isinstance(e, owlready2.ThingClass)]
            pairs |= {(a, b) for a in members for b in members if a < b}
        return sorted(pairs)

    # ------------------------------------------------------------------ #
    # Scenes
    # ------------------------------------------------------------------ #
    def pizza_scene(self, toppings: typing.Sequence[str], base: typing.Optional[str],
                    country: typing.Optional[str]):
        """Build the interpretation of a single pizza.

        :return: the scene and a dict mapping ``pizza``, ``base``, ``country``
            and ``toppings`` (list) to object indices.
        """
        scene = Scene()
        index = dict(pizza=scene.add({"Pizza"}), toppings=[], base=None, country=None)
        for t in toppings:
            i = scene.add({t})
            index["toppings"].append(i)
            scene.relate("hasTopping", index["pizza"], i)
            if t in self._spiciness:
                s = scene.add({self._spiciness[t]}, visible=False)
                scene.relate("hasSpiciness", i, s)
        if base:
            index["base"] = scene.add({base})
            scene.relate("hasBase", index["pizza"], index["base"])
        if country:
            told = {c.name for c in self._individuals[country].is_a if isinstance(c, owlready2.ThingClass)}
            index["country"] = scene.add(told, individual=country)
            scene.relate("hasCountryOfOrigin", index["pizza"], index["country"])
        return scene, index

    def role_extensions(self, scene: Scene) -> typing.Dict[str, typing.Set[typing.Tuple[int, int]]]:
        ext = {name: set(scene.relations.get(name, ())) for name in self._props}
        changed = True
        while changed:
            changed = False
            for name, prop in self._props.items():
                new = set(ext[name])
                for sup in prop.is_a:
                    if isinstance(sup, owlready2.ObjectPropertyClass) and sup.name in ext:
                        if not ext[name] <= ext[sup.name]:
                            ext[sup.name] |= ext[name]
                            changed = True
                inv = prop.inverse_property
                if inv is not None:
                    new |= {(b, a) for a, b in ext[inv.name]}
                if owlready2.TransitiveProperty in prop.is_a:
                    new |= {(a, d) for a, b in new for c, d in new if b == c}
                if new != ext[name]:
                    ext[name] = new
                    changed = True
        return ext

    def labels(self, scene: Scene) -> typing.Tuple[typing.List[typing.Set[str]], typing.Dict[str, typing.Set]]:
        """Class memberships (incl. nominals) of every object and role extensions."""
        evaluator = _Evaluator(self, scene, self.role_extensions(scene))
        memberships = []
        for o in range(len(scene.told_types)):
            classes = {name for name in self._classes if evaluator.member(o, name)}
            if scene.individuals[o] is not None:
                classes.add(nominal(scene.individuals[o]))
            memberships.append(classes)
        return memberships, evaluator.ext


class _Evaluator:
    def __init__(self, ontology: PizzaOntology, scene: Scene, ext):
        self.o = ontology
        self.scene = scene
        self.ext = ext
        self.memo = {}
        self.active = set()
        self.told = [set().union(*[ontology._ancestors[t] for t in types]) if types else set()
                     for types in scene.told_types]

    def member(self, obj: int, name: str) -> bool:
        key = (obj, name)
        if key in self.memo:
            return self.memo[key]
        if name in self.told[obj]:
            return True
        if key in self.active:
            # Cyclic dependency (e.g. CheesyPizza ≡ Pizza ⊓ ..., when asking for Pizza): fall back to told types.
            return False
        self.active.add(key)
        result = any(self.eval(obj, d) for c in self.o._defined_below[name] for d in c.equivalent_to)
        self.active.discard(key)
        if not self.active:
            self.memo[key] = result
        return result

    def successors(self, obj, prop):
        if isinstance(prop, owlready2.Inverse):
            return [a for a, b in self.ext[prop.property.name] if b == obj]
        return [b for a, b in self.ext[prop.name] if a == obj]

    def eval(self, obj: int, expr) -> bool:
        if expr is owlready2.Thing:
            return True
        if expr is owlready2.Nothing:
            return False
        if isinstance(expr, owlready2.ThingClass):
            return self.member(obj, expr.name)
        if isinstance(expr, owlready2.And):
            return all(self.eval(obj, e) for e in expr.Classes)
        if isinstance(expr, owlready2.Or):
            return any(self.eval(obj, e) for e in expr.Classes)
        if isinstance(expr, owlready2.Not):
            return not self.eval(obj, expr.Class)
        if isinstance(expr, owlready2.OneOf):
            return self.scene.individuals[obj] in {i.name for i in expr.instances}
        if isinstance(expr, owlready2.Restriction):
            succ = self.successors(obj, expr.property)
            filler = expr.value if expr.value is not None else owlready2.Thing
            if expr.type == owlready2.VALUE:
                return any(self.scene.individuals[s] == filler.name for s in succ)
            if expr.type == owlready2.SOME:
                return any(self.eval(s, filler) for s in succ)
            if expr.type == owlready2.ONLY:
                return all(self.eval(s, filler) for s in succ)
            count = sum(self.eval(s, filler) for s in succ)
            if expr.type == owlready2.MIN:
                return count >= expr.cardinality
            if expr.type == owlready2.MAX:
                return count <= expr.cardinality
            if expr.type == owlready2.EXACTLY:
                return count == expr.cardinality
        raise NotImplementedError(f"Unsupported class expression: {expr!r}")
