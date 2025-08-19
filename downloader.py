import SoccerNet
from SoccerNet.Downloader import SoccerNetDownloader
mySoccerNetDownloader=SoccerNetDownloader(LocalDirectory="./")


# mySoccerNetDownloader.downloadDataTask(task="calibration", split=["train","valid","test","challenge"])
mySoccerNetDownloader.downloadDataTask(task="calibration-2023", split=["train","valid","test","challenge"])