import os
import numpy as np


def format_data_statistics(data_name, data_x, data_y):
    """Format statistics of the dataset for display."""
    s = "statistics for %s\n" % data_name
    s += "data #: %d, shape %s\n" % (len(data_x), str(np.asarray(data_x).shape))
    if len(data_y) > 0:
        s += "positive ratio: %.5f, max %f, min %f\n" % (
            np.mean(data_y),
            np.max(data_y),
            np.min(data_y),
        )
    s += "\n"
    return s


def keep_latest_files(path, n_keep):
    """Keep only the n_keep latest files in a directory."""

    def sorted_ls(path):
        mtime = lambda f: os.stat(os.path.join(path, f)).st_mtime
        return list(sorted(os.listdir(path), key=mtime))

    files = sorted_ls(path)
    if len(files) < n_keep:
        return

    del_list = files[0 : (len(files) - n_keep)]
    for dfile in del_list:
        os.remove(os.path.join(path, dfile))


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
