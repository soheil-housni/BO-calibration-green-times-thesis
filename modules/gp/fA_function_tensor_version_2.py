import numpy as np
import sumolib
import pandas as pd
from src.green_time_functions import update_green_time_dict
import torch


class UpdatedFAFunctionLinearRegresion():
    def __init__(self,
                 df_gt,
                 corridors_df,
                 complete_corridors_connexions_df,
                 connexions_green_time_extractor,
                 dtype,
                 connexions_routes_correspondance_tensor,
                 cycle_time=90,
                 scaling_loss_factor=1):

        self.df_gt=df_gt
        self.corridors_df=corridors_df
        self.cycle_time=cycle_time
        self.scaling_loss_factor=scaling_loss_factor
        self.connexions_green_time_extractor=connexions_green_time_extractor
        self.dtype=dtype
        self.connexions_routes_correspondance_tensor=connexions_routes_correspondance_tensor

        self.complete_corridors_connexions_df=complete_corridors_connexions_df

        self.corridors_df=self.corridors_df.sort_values(by="route_str_str")

        self.corridors_df_gt=self.corridors_df.copy()
        
        tt_dict = self.df_gt.set_index("edge_id")["average_traveltime"].to_dict()

        def extract_route_traveltime(route,tt_dict):
            route_traveltime=[]
            for edge in route:
                route_traveltime.append(tt_dict[edge])
            return np.sum(route_traveltime)
        
        self.corridors_df_gt["route_sum_average_traveltime"]=self.corridors_df_gt["route"].apply(extract_route_traveltime,args=(tt_dict,))
        self.corridors_df_gt["delay_factor"]=self.corridors_df_gt["route_sum_average_traveltime"]/self.corridors_df_gt["route_sum_ff_tt"]

        self.index_to_vary,self.index_to_change,self.index_const,self.n_phases,self.tensor_matrix,all_connexion_phases_df=self.connexions_green_time_extractor.fix_data_preparation()


    def fA(self, x_init):
            self.route_travel_times_true_values=torch.tensor(self.corridors_df_gt["route_sum_average_traveltime"].values,dtype=self.dtype).reshape(*([1]*(x_init.ndim-1)),-1)
            predictors=self.predictors_generation(x_init)
            predicted_route_traveltime_values=self.extract_connexion_route_traveltime(x_init,predictors)
            route_mse=torch.square((predicted_route_traveltime_values/self.scaling_loss_factor)-(self.route_travel_times_true_values/self.scaling_loss_factor)).mean(dim=-1,keepdim=True)
            return route_mse

    def fA_traveltime(self, x_init):
         predictors=self.predictors_generation(x_init)
         predicted_route_traveltime_values=self.extract_connexion_route_traveltime(x_init,predictors)
         return predicted_route_traveltime_values

    def extract_routes_average_green_times(self,x_init):
         self.connexion_demand=torch.tensor(self.complete_corridors_connexions_df["connexion_demand"].values,dtype=self.dtype).reshape(*([1]*(x_init.ndim-1)),-1)
         routes_green_duration_vector=self.connexions_green_time_extractor.extraction_connexions_green_time(x_init,
                                                                                                             self.index_to_vary,
                                                                                                             self.index_to_change,
                                                                                                             self.index_const,
                                                                                                             self.n_phases,
                                                                                                             self.tensor_matrix)
         
         weighted_connexion_green_time=routes_green_duration_vector*self.connexion_demand
         self.route_connexion_demand=torch.matmul(self.connexion_demand,self.connexions_routes_correspondance_tensor)
         average_routes_green_times=torch.matmul(weighted_connexion_green_time,self.connexions_routes_correspondance_tensor)/self.route_connexion_demand
         return average_routes_green_times
         
         

    def extract_connexion_route_traveltime(self,x_init,predictors):
        predicted_connexion_delay_factor_values=self.linear_regression_model(predictors)
        predicted_connexion_traveltime_values=predicted_connexion_delay_factor_values*self.route_ff_tt
        self.connexion_demand=torch.tensor(self.complete_corridors_connexions_df["connexion_demand"].values,dtype=self.dtype).reshape(*([1]*(x_init.ndim-1)),-1)

        weighted_predicted_connexion_traveltime_values=predicted_connexion_traveltime_values*self.connexion_demand

        self.route_connexion_demand=torch.matmul(self.connexion_demand,self.connexions_routes_correspondance_tensor)

        predicted_route_traveltime_values=torch.matmul(weighted_predicted_connexion_traveltime_values,self.connexions_routes_correspondance_tensor)/self.route_connexion_demand

        return predicted_route_traveltime_values
        

    def linear_regression_model(self,predictors):

            self.coeffs=(-6.40621988e+00,8.57352254e+01,-7.41941697e+00,1.10365529e+01,1.86797158e-01,4.04908884e-01,-2.79010501e-04,-1.20503437e+01)
            #coeffs=(-8.11543417e+00,2.68213576e+01,-3.15368168e-01,1.43056294e+00,\
                    #1.70163915e-02,8.80479001e-01,-1.50335760e-03,-1.22542459e+00)

            b0,b1,b2,b3,b4,b5,b6,b7=self.coeffs
    
            coeff=torch.tensor([b0,b1,b2,b3,b4,b5,b6,b7],dtype=self.dtype).unsqueeze(1)
    
            result=coeff[0]+torch.matmul(predictors,coeff[1:])
            result[result<0]=1
    
            return result.squeeze(-1)
    
    
    def predictors_generation(self,x_init):
        self.route_ff_tt=torch.tensor(self.complete_corridors_connexions_df["route_sum_ff_tt"].values,dtype=self.dtype).reshape(*([1]*(x_init.ndim-1)),-1)
        self.route_sum_length=torch.tensor(self.complete_corridors_connexions_df["route_sum_length"].values,dtype=self.dtype).reshape(*([1]*(x_init.ndim-1)),-1)
        self.route_average_ff_speed=torch.tensor(self.complete_corridors_connexions_df["route_ff_speed"].values,dtype=self.dtype).reshape(*([1]*(x_init.ndim-1)),-1)


        routes_green_duration_vector=self.connexions_green_time_extractor.extraction_connexions_green_time(x_init,
                                                                                                    self.index_to_vary,
                                                                                                    self.index_to_change,
                                                                                                    self.index_const,
                                                                                                    self.n_phases,
                                                                                                    self.tensor_matrix)

        proport_ff_tt=(routes_green_duration_vector/self.cycle_time)*self.route_ff_tt
        inverse_proport_ff_tt=1/proport_ff_tt
        normalized_gt=routes_green_duration_vector/self.route_ff_tt
        normalized_critical_gt=(27.79340206/(self.route_ff_tt-0.10356882)) + 0.10519363
        normalized_critical_gt_diff=normalized_gt-normalized_critical_gt
        critical_ff_speed_length_product=normalized_critical_gt_diff*self.route_sum_length*self.route_average_ff_speed
        square_inverse_proport_ff_tt=torch.square(inverse_proport_ff_tt)

        route_ff_tt_expanded=self.route_ff_tt.expand(*routes_green_duration_vector.shape[:-1],-1)
        route_average_ff_speed_expanded=self.route_average_ff_speed.expand(*routes_green_duration_vector.shape[:-1],-1)

        predictors=torch.stack([inverse_proport_ff_tt,normalized_gt,normalized_critical_gt_diff,route_ff_tt_expanded,route_average_ff_speed_expanded,critical_ff_speed_length_product,square_inverse_proport_ff_tt],dim=-1)
        predictors=predictors.to(dtype=self.dtype)

        return predictors

        