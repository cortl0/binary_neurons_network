/*
 *   binary neurons network
 *   created by Ilya Shishkin
 *   cortl@yandex.ru
 *   https://github.com/cortl0/binary_neurons_network
 *   Licensed under the GNU Affero General Public License v3.0 or later
 */

#ifndef BRAIN_TOOLS_WEB_H
#define BRAIN_TOOLS_WEB_H

#include <fstream>

#include <QString>
#include <QFileDialog>
#include <QMessageBox>

#include "common/bnn_tools.h"

namespace bnn
{

struct brain_tools_web : bnn_tools
{
    QString brain_get_representation();
    QString brain_get_state();
    QString version = QString("0");
    std::map<u_word, u_word> graphical_representation();

    virtual ~brain_tools_web();
    brain_tools_web(const bnn_settings&);
    void load();
    void resize(u_word brainBits);
    void save();
    void stop();
};

} // namespace bnn

#endif // BRAIN_TOOLS_WEB_H
