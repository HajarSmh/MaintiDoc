import functools
import threading


def once(fn):
    """Mémoïse une fonction SANS argument, de façon sûre entre threads.

    functools.lru_cache peut exécuter la fonction deux fois si deux requêtes arrivent en même temps au démarrage :
    pour un modèle de 2 Go, un client de base verrouillée ou un agent (avec sa mémoire de pause), c'est un défaut.
    """
    lock, box = threading.Lock(), []

    @functools.wraps(fn)
    def wrapper():
        if not box:
            with lock:
                if not box:
                    box.append(fn())
        return box[0]

    wrapper.cache_clear = box.clear
    return wrapper
