"""Paths of the data on each computer and on the cluster, and copying it with ssh / rsync."""

import os
import shlex
import socket
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# IDIBAPS_TV_PROJECTS = "/archive/training_village/"
IDIBAPS_TV_PROJECTS = "/storage/training_village/"
# every folder of the cluster with projects: the current ones, and the archived ones
CLUSTER_FOLDERS = ("/storage/training_village", "/archive/training_village")
# the computers of the cluster: there, commands run directly instead of through ssh
CLUSTER_HOSTS = ("minibaps", "minibaps2")


# set this environment variable to read the data from another folder (e.g. a
# sample dataset) instead of the folder of this computer
DATA_PATH_VARIABLE = "LECILAB_DATA_PATH"


def get_outpath():
    """
    Folder with the data of every project (<folder>/<project>/sessions/...).
    It is the LECILAB_DATA_PATH environment variable if it is set, or the
    folder of this computer (by hostname).
    """
    if os.environ.get(DATA_PATH_VARIABLE):
        return os.environ[DATA_PATH_VARIABLE]
    hostname = socket.gethostname()
    paths = {
        "lorena-ThinkPad-E550": "/home/emma/Desktop/EloiJacomet/data",
        "tectum": "/mnt/c/Users/HMARTINEZ/LeCiLab/data/behavioral_data",
        "tudou": "/home/kudongdong/data/LeciLab/behavioral_data",
        "setup2": "/home/kudongdong/Documents/data/LeciLab/behavioral_data",
        "minibaps": "/storage/training_village",
        "minibaps2": "/storage/training_village",
    }
    return paths.get(hostname, "default/path")


def get_idibaps_cluster_credentials():
    hostname = socket.gethostname()
    if hostname == "tectum":
        return {
            "username": "hvergara",
            "host": "mini2",
            # "port": 443,
        }
    elif hostname == "tudou":
        return {
            "username": "kudongdong",
            "host": "mini",
        }
    elif hostname == "setup2":
        return {
            "username": "kudongdong",
            "host": "mini",
        }
    else:
        raise ValueError("Unknown host")


def run_on_cluster(command: str) -> Tuple[bytes, str]:
    """
    Runs a shell command on the cluster, in one ssh connection (or directly, if
    this computer is the cluster). Returns its output, as bytes, and its error
    messages. It never asks for a password: without access, the output is empty
    and the error says why.
    """
    if socket.gethostname() in CLUSTER_HOSTS:
        arguments = ["sh", "-c", command]
    else:
        login = get_idibaps_cluster_credentials()
        options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
        arguments = ["ssh", *options, f"{login['username']}@{login['host']}", command]
    result = subprocess.run(arguments, capture_output=True)
    return result.stdout, result.stderr.decode("utf-8", errors="replace").strip()


def download_subjects(
    projects: Dict[str, List[str]],
    folder: str = CLUSTER_FOLDERS[0],
    root: Optional[Union[str, Path]] = None,
) -> bool:
    """
    Copies the trials of several subjects (<project>/sessions/<subject>/<subject>.csv)
    from the cluster to the data folder of this computer, in one rsync. Only what
    changed since the last copy is sent. An older local copy is replaced.

    Args:
        projects: the subjects of each project, e.g. {"COT_cannula_GAD2_data": ["NUO057"]}.
        folder: folder of the cluster with the projects (one of CLUSTER_FOLDERS).
        root: where to copy them (get_outpath() by default).

    Returns True if every file was copied; if not, prints which ones failed.
    """
    login = get_idibaps_cluster_credentials()
    root = root if root is not None else get_outpath()
    files = [f"{project}/sessions/{s}/{s}.csv" for project, subjects in projects.items() for s in subjects]
    origin = f"{login['username']}@{login['host']}:{shlex.quote(folder)}/"
    command = ["rsync", "-tz", "--partial", "--files-from=-", origin, f"{root}/"]
    result = subprocess.run(command, input="\n".join(files), text=True, capture_output=True)
    if result.returncode != 0:
        print(f"Some files were not copied:\n{result.stderr.strip()}")
    return result.returncode == 0


def get_server_projects() -> List[str]:
    credentials = get_idibaps_cluster_credentials()
    return get_folders_from_server(credentials, IDIBAPS_TV_PROJECTS)


def get_folders_from_server(credentials: dict, path: str) -> List[str]:
    # Create a single SSH connection to the remote server
    ssh_command = f"ssh {credentials['username']}@{credentials['host']} " f"'ls {path}'"
    result = subprocess.run(ssh_command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    # Decode the output and split it into a list of folder names
    if result.returncode == 0:
        folders = result.stdout.decode("utf-8").strip().split("\n")
    else:
        print(f"Error: {result.stderr.decode('utf-8')}")
        folders = []
    # Filter out any unwanted folders (e.g., .git)
    folders = [folder for folder in folders if not folder.startswith(".")]

    return folders


def get_animals_in_project(project_name: str) -> List[str]:
    credentials = get_idibaps_cluster_credentials()
    folders = get_folders_from_server(
        credentials,
        f"{IDIBAPS_TV_PROJECTS}{project_name}/sessions/",
    )

    # filter out any unwanted folders (e.g., .csv)
    folders = [folder for folder in folders if not folder.endswith(".csv")]

    return folders


def get_files_for_animal(project_name: str, animal_name: str) -> List[str]:
    credentials = get_idibaps_cluster_credentials()
    files = get_folders_from_server(
        credentials,
        f"{IDIBAPS_TV_PROJECTS}{project_name}/sessions/{animal_name}/",
    )

    return files


def rsync_cluster_data(
    project_name: str,
    file_path: str,
    credentials: dict,
    local_path: str,
    exclude: Optional[List[str]] = None,
) -> bool:
    """
    This method syncs the session data from the server to the local machine.
    """
    remote_path = f"{credentials['username']}@{credentials['host']}:{IDIBAPS_TV_PROJECTS}{project_name}/{file_path}"
    rsync_command = "rsync -avz"
    if exclude:
        for pattern in exclude:
            rsync_command += f" --exclude='{pattern}'"
    rsync_command += f" {remote_path} {local_path}"
    result = subprocess.run(rsync_command, shell=True)
    if result.returncode != 0:
        print(f"Error syncing data for {file_path} (rsync error {result.returncode})")
    return result.returncode == 0


def rsync_specific_file(
    file_path: str,
    credentials: dict,
    local_path: str,
) -> bool:
    """
    This method syncs the session data from the server to the local machine.
    """
    remote_path = f"{credentials['username']}@{credentials['host']}:{file_path}"
    rsync_command = f"rsync -avz {remote_path} {local_path}"
    result = subprocess.run(rsync_command, shell=True)
    if result.returncode != 0:
        print(f"Error syncing data for {file_path} (rsync error {result.returncode})")
    return result.returncode == 0
