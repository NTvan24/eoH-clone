import numpy as np
import time
from joblib import Parallel, delayed
import os
import types
import warnings
import sys
import json
from utils import readTSPRandom
from gls.gls_run import solve_instance
import time
import sys

class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()

class TSPGLS_EVA():
    def __init__(self, problem_size, test_all=False,test_id = "") -> None:
        self.problem_size = problem_size
        
        
        self.time_limit = 10 # maximum 10 seconds for each instance
        self.ite_max = 1000 # maximum number of local searchs in GLS for each instance
        self.perturbation_moves = 1 # movers of each edge in each perturbation
        path = os.path.dirname(os.path.abspath(__file__))
        self.test_id = test_id
        if test_all==True:
            self.instance_path = path+f'/TestingData/TSP{self.problem_size}.pkl' #,instances=None,instances_name=None,instances_scale=None
            self.debug_mode=False
            self.coords,self.instances,self.opt_costs = readTSPRandom.read_instance_all(self.instance_path)
            self.n_inst_eva = min(300,len(self.coords)) # a small value for test only, default = all instance
            
        else:
            if len(test_id)==0:
                print("Chưa nhập id")
                assert 1==0
            self.instance_path = path+f'/TestingData/{self.test_id}.pkl' #,instances=None,instances_name=None,instances_scale=None
            self.debug_mode=False
            self.coords,self.instances,self.opt_costs = readTSPRandom.read_instance_all(self.instance_path)
            self.n_inst_eva = 1
        
        from prompts import GetPrompts
        self.prompts = GetPrompts()


    def tour_cost(self,instance, solution, problem_size):
        cost = 0
        for j in range(problem_size - 1):
            cost += np.linalg.norm(instance[int(solution[j])] - instance[int(solution[j + 1])])
        cost += np.linalg.norm(instance[int(solution[-1])] - instance[int(solution[0])])
        return cost

    def generate_neighborhood_matrix(self,instance):
        instance = np.array(instance)
        n = len(instance)
        neighborhood_matrix = np.zeros((n, n), dtype=int)

        for i in range(n):
            distances = np.linalg.norm(instance[i] - instance, axis=1)
            sorted_indices = np.argsort(distances)  # sort indices based on distances
            neighborhood_matrix[i] = sorted_indices

        return neighborhood_matrix

    def evaluateGLS(self,heuristic):

        gaps = np.zeros(self.n_inst_eva)

        for i in range(self.n_inst_eva):
            gap = solve_instance(i,self.opt_costs[i],  
                                 self.instances[i], 
                                 self.coords[i],
                                 self.time_limit,
                                 self.ite_max,
                                 self.perturbation_moves,
                                 heuristic, debug=False)
            gaps[i] = gap

        return np.mean(gaps)
    

    # def evaluateGLS(self,heuristic):

    #     nins = 64    
    #     gaps = np.zeros(nins)

    #     print("Start evaluation ...")   

    #     inputs = [(x,self.opt_costs[x],  self.instances[x], self.coords[x],self.time_limit,self.ite_max,self.perturbation_moves) for x in range(nins)]
    #     #gaps = Parallel(n_jobs=nins)(delayed(solve_instance)(*input) for input in inputs)
    #     try:
    #             gaps = Parallel(n_jobs= 4, timeout = self.time_limit*1.1)(delayed(solve_instance)(*input) for input in inputs)
    #     except:
    #             print("### timeout or other error, return a large fitness value ###")
    #             return 1E10
    #     return np.mean(gaps)


    # def evaluate(self):
    #     try:        
    #         fitness = self.evaluateGLS()
    #         return fitness
    #     except Exception as e:
    #         print("Error:", str(e))  # Print the error message
    #         return None

    def evaluate(self, code_string):
        try:
            # Suppress warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                # Create a new module object
                heuristic_module = types.ModuleType("heuristic_module")
                
                # Execute the code string in the new module's namespace
                exec(code_string, heuristic_module.__dict__)

                # Add the module to sys.modules so it can be imported
                sys.modules[heuristic_module.__name__] = heuristic_module

                #print(code_string)
                fitness = self.evaluateGLS(heuristic_module)

                return fitness
            
        except Exception as e:
            #print("Error:", str(e))
            return None
import re
import os
import json
import time
import re
import statistics
import sys
def main():
    """
    # Lấy danh sách test_id (tên file không có .pkl)
    EXCLUDE_IDS = {"TSP100", "TSP20", "TSP50"}

    test_ids = [
        os.path.splitext(f)[0]
        for f in os.listdir(TESTING_DATA_DIR)
        if f.endswith(".pkl") and os.path.splitext(f)[0] not in EXCLUDE_IDS
    ]
    """
    TESTING_DATA_DIR = "/data/ndloc_bk/ntVan/Project/Clone/EoH/examples/user_tsp_gls/TestingData"
    LOG_DIR = "/data/ndloc_bk/ntVan/Project/Clone/log"
    POP_DIR = "/data/ndloc_bk/ntVan/Project/Clone/EoH/examples/user_tsp_gls/results/pops_best"

    os.makedirs(LOG_DIR, exist_ok=True)
    """
    test_ids=["dsj1000"]
    print("Test IDs to evaluate:", test_ids)
    
    for test_id in test_ids:
        
        log_path = os.path.join(LOG_DIR, f"{test_id}.log")

        # Redirect toàn bộ print vào file log
        with open(log_path, "w") as log_file:
            print(f"==================== START TEST_ID: {test_id} ====================")
            sys.stdout = Tee(sys.__stdout__, log_file)

            print(f"==================== START TEST_ID: {test_id} ====================")

            problem_size = int(re.search(r'\d+$', test_id).group())
            all_each_id = []

            for gen_id in range(3,7):
                print(f"\nStart Evaluate generation {gen_id}!")

                pop_file = os.path.join(
                    POP_DIR,
                    f"population_generation_{gen_id}.json"
                )

                with open(pop_file, 'r') as file:
                    data = json.load(file)
                    code = data['code']

                print("___________________________________________________________________________")

                all_fitness = []
                for run_id in range(3):
                    print(f"Run {run_id + 1}")

                    prob = TSPGLS_EVA(
                        problem_size,
                        test_all=False,
                        test_id=test_id
                    )

                    start = time.time()
                    fitness = prob.evaluate(code)
                    end = time.time()

                    print(f"Problem size: {problem_size}, gap: {fitness:.3f}")
                    print(f"Evaluate time: {end - start:.6f} seconds!")

                    all_fitness.append(fitness)

                avg_gap = statistics.mean(all_fitness)
                print(f"Generation: {gen_id}. Average gap: {avg_gap:.3f}")

                all_each_id.append(float(avg_gap))

            print("\nFinal average gaps by generation:")
            print(all_each_id)
            print(f"==================== END TEST_ID: {test_id} ====================\n")

        # Restore stdout sau mỗi test_id
        sys.stdout = sys.__stdout__
        print(f"==================== END TEST_ID: {test_id} ====================\n")
    """


    print(f"==================== START TEST ====================")

    problem_size = 100
    all_each_id = []

    for gen_id in range(11):
        print(f"\nStart Evaluate generation {gen_id}!")

        pop_file = os.path.join(
            POP_DIR,
            f"population_generation_{gen_id}.json"
        )

        with open(pop_file, 'r') as file:
            data = json.load(file)
            code = data['code']

        print("___________________________________________________________________________")

        
        

        prob = TSPGLS_EVA(
            problem_size,
            test_all=True
        )

        start = time.time()
        fitness = prob.evaluate(code)
        end = time.time()

        print(f"Problem size: {problem_size}, gap: {fitness:.3f}")
        print(f"Evaluate time: {end - start:.6f} seconds!")

            

        
        print(f"Generation: {gen_id}. Average gap: {fitness:.3f}")

        all_each_id.append(float(fitness))

    print("\nFinal average gaps by generation:")
    print(all_each_id)
    print(f"==================== END TEST ====================\n")
if __name__ == "__main__":
    main()

