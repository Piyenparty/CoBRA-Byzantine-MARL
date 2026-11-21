from .nq_learner import NQLearner
from .max_q_learner import MAXQLearner
from .dmaq_qatten_learner import DMAQ_qattenLearner

REGISTRY = {}
REGISTRY["nq_learner"] = NQLearner
REGISTRY["max_q_learner"] = MAXQLearner
REGISTRY["dmaq_qatten_learner"] = DMAQ_qattenLearner
