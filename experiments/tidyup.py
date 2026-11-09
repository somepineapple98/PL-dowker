import os

file_path = os.path.dirname(os.path.realpath(__file__)) + "/data/"
file_name = file_path + "graph-points.csv"
temp_file_name = file_path + "graph-points.temp.csv"

os.replace(temp_file_name,file_name)