from eoh import eoh
from eoh.utils.getParas import Paras
from prob import TSPGLS

# Parameter initilization #
paras = Paras() 

# Set your local problem
problem_local = TSPGLS()

# Set parameters #
paras.set_paras(method = "eoh",    # ['ael','eoh']
                problem = problem_local, # Set local problem, else use default problems
                llm_api_endpoint = "api.openai.com", # set your LLM endpoint
                llm_api_key = "",   # set your key
                llm_model = "gpt-4o-mini",
                ec_pop_size = 5, # number of samples in each population
                ec_n_pop = 2,  # number of populations
                exp_n_proc = 4,  # multi-core parallel
                exp_debug_mode = False,
                eva_numba_decorator = False,
                eva_timeout = 100

                # Set the maximum evaluation time for each heuristic !
                # Increase it if more instances are used for evaluation !
                ) 

# initilization
evolution = eoh.EVOL(paras)

# run 
evolution.run()